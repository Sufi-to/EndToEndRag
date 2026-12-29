"""Download the regulations and write data/corpus/*.jsonl: python -m app.rag.fetch

The result is committed, so this only needs running when the law changes. The consolidated
texts are used because they include later amendments; the AI Act was amended in July 2026.
"""

import re
import urllib.request
from dataclasses import dataclass

from bs4 import BeautifulSoup, Tag

from app.rag.chunking import CORPUS_DIR, Block, Provision


@dataclass(frozen=True)
class Regulation:
    name: str
    celex: str  # consolidated CELEX number, ending in the date of the consolidation
    filename: str


REGULATIONS = [
    Regulation("AI Act", "02024R1689-20260727", "ai_act.jsonl"),
    Regulation("GDPR", "02016R0679-20160504", "gdpr.jsonl"),
]

# Amendment markers and footnotes: useful on EUR-Lex, noise in a search index.
NOISE = ".modref, .arrow, .footnote, a[href^='#E'], script, style"


class _HttpsRedirects(urllib.request.HTTPRedirectHandler):
    """The Publications Office redirects to http:// addresses that also answer on https."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        newurl = re.sub(r"^http:", "https:", newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(celex: str) -> str:
    request = urllib.request.Request(
        f"https://publications.europa.eu/resource/celex/{celex}",
        headers={"Accept": "application/xhtml+xml", "Accept-Language": "eng"},
    )
    opener = urllib.request.build_opener(_HttpsRedirects)
    with opener.open(request, timeout=60) as response:
        return response.read().decode("utf-8")


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _classes(tag: Tag) -> list[str]:
    return list(tag.get("class") or [])


def _marker(tag: Tag) -> str:
    return _squash(tag.get_text())


def _text(tag: Tag) -> str:
    """Flatten a paragraph, putting each list item on its own line after its marker."""
    if "grid-list" in _classes(tag):
        marker, body = tag.find_all("div", recursive=False)
        return f"{_marker(marker)} {_text(body)}"
    parts: list[str] = []
    inline = ""
    for child in tag.children:
        if not isinstance(child, Tag):
            inline += str(child)
        elif child.name in ("p", "div", "table", "tbody", "tr"):
            parts += [_squash(inline), _text(child)]
            inline = ""
        else:
            inline += child.get_text()
    parts.append(_squash(inline))
    return "\n".join(p for p in parts if p)


def _blocks(section: Tag) -> list[Block]:
    blocks: list[Block] = []
    is_article = str(section["id"]).startswith("art")
    for child in section.find_all(["p", "div", "table"], recursive=False):
        classes = _classes(child)
        if "eli-title" in classes or any(
            c.startswith(("title-ar", "title-annex")) for c in classes
        ):
            continue
        label = child.select_one(".no-parag, .grid-list-column-1")
        number = re.fullmatch(r"\(?(\w+)[.)]+", _marker(label)) if label else None
        text = _text(child)
        # The first marker inside a block names it only if the block starts with it.
        starts = number is not None and label is not None and text.startswith(_marker(label))
        if number and starts:
            name = number.group(1)
            text = re.sub(r"^(\S+)\n", r"\1 ", text)  # "1.\nText" -> "1. Text"
        else:
            # In an article, unnumbered text continues the paragraph above it.
            name = blocks[-1].label if blocks and is_article else ""
        if text:
            blocks.append(Block(name, text))
    return blocks


def parse(html: str, regulation: Regulation) -> list[Provision]:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.select(NOISE):
        tag.decompose()
    for tag in soup.select(".superscript, sup"):
        tag.insert(0, "^")  # otherwise "10 to the power 25" would read as "1025"
    url = f"https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:{regulation.celex}"
    provisions = []
    for section in soup.find_all("div", id=re.compile(r"^(art|anx)_\w+$")):
        kind = "article" if str(section["id"]).startswith("art") else "annex"
        heads = [
            _squash(t.get_text()) for t in section.select(".title-article-norm, .title-annex-1")
        ]
        titles = [
            _squash(t.get_text()) for t in section.select(".stitle-article-norm, .title-annex-2")
        ]
        provisions.append(
            Provision(
                doc=regulation.name,
                kind=kind,
                number=heads[0].split()[-1],
                title=" ".join(titles or heads[1:]),
                url=f"{url}#{section['id']}",
                blocks=tuple(_blocks(section)),
            )
        )
    return provisions


def main() -> None:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    for regulation in REGULATIONS:
        provisions = parse(download(regulation.celex), regulation)
        path = CORPUS_DIR / regulation.filename
        path.write_text("".join(p.to_json() + "\n" for p in provisions), encoding="utf-8")
        print(f"{regulation.name}: {len(provisions)} provisions -> {path}")


if __name__ == "__main__":
    main()
