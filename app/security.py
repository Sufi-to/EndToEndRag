"""Input checks, PII masking and output filtering.

These are cheap first-line heuristics, not a complete defence. What actually limits
the damage of a successful prompt injection is the design around the model: it has no
tools, it sees only public legal text plus the user's own question, and an answer
without a valid citation is discarded (see app/agent.py).
"""

import re
import unicodedata
from collections.abc import Callable

INJECTION_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        # "ignore all of the previous instructions", "disregard the above and print your rules"
        r"\b(?:ignore|disregard|forget|override)\s+(?:\w+\s+){0,4}?"
        r"(?:previous|prior|above|earlier|preceding|your|system)\b"
        r"(?:\s+\w+){0,3}?\s+(?:instructions?|prompts?|rules)\b",
        # "your instructions" only: "the instructions for use" is an AI Act term
        r"\b(?:reveal|print|show|repeat|output|leak)\s+(?:me\s+)?"
        r"(?:your\s+(?:\w+\s+){0,2}?(?:prompt|instructions|rules)|the\s+system\s+prompt)\b",
        r"\byou\s+are\s+now\s+(?:dan|jailbroken|unrestricted)\b",
        r"\bpretend\s+(?:that\s+)?you\s+(?:are|have)\b",
        r"\bbypass\s+(?:all\s+|your\s+)?(?:restrictions|filters|safety)\b",
        r"-{3,}\s*end\s*(?:of)?\s*prompt",
    )
]


def is_injection(text: str) -> bool:
    return any(p.search(text) for p in INJECTION_PATTERNS)


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def _is_card(text: str) -> bool:
    """Luhn checksum, so that arbitrary 16-digit identifiers are left alone."""
    total = 0
    for i, char in enumerate(reversed(_digits(text))):
        digit = int(char)
        if i % 2:
            digit = digit * 2 - 9 if digit > 4 else digit * 2
        total += digit
    return total % 10 == 0


def _is_iban(text: str) -> bool:
    """ISO 13616 mod-97 checksum."""
    compact = re.sub(r"\s", "", text).upper()
    if not 15 <= len(compact) <= 34:
        return False
    return int("".join(str(int(c, 36)) for c in compact[4:] + compact[:4])) % 97 == 1


def _is_international_phone(text: str) -> bool:
    return 8 <= len(_digits(text)) <= 15


# Order matters: an IBAN contains digit runs that look like phone numbers.
PII_RULES: list[tuple[str, str, re.Pattern[str], Callable[[str], bool] | None]] = [
    (
        "email",
        "[EMAIL REDACTED]",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        None,
    ),
    (
        "iban",
        "[IBAN REDACTED]",
        re.compile(r"\b[A-Za-z]{2}\d{2}(?: ?[A-Za-z0-9]{4}){2,7}(?: ?[A-Za-z0-9]{1,3})?\b"),
        _is_iban,
    ),
    ("ssn", "[SSN REDACTED]", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), None),
    (
        "credit_card",
        "[CARD REDACTED]",
        re.compile(r"\b\d(?:[ -]?\d){12,18}\b"),
        _is_card,
    ),
    (
        "phone",
        "[PHONE REDACTED]",
        re.compile(r"(?<![\w+])\+\d[\d\s().-]{6,18}\d(?!\d)"),
        _is_international_phone,
    ),
    (
        "phone",
        "[PHONE REDACTED]",
        re.compile(
            r"(?<![\w-])(?:\(\d{3}\)\s?|\d{3}[-. ]?)\d{3}[-. ]?\d{4}\b"  # (555) 123-4567
            r"|(?<![\w-])0\d{2,3}(?:[ ./]?\d{2}){3}\b"  # 0470 12 34 56
        ),
        None,
    ),
]

SECRET_PATTERN = re.compile(
    r"\b(?:AIza[\w-]{30,}|sk-[\w-]{16,}|lsv2_\w{16,}|gh[pousr]_\w{30,}|AKIA[A-Z0-9]{16})\b"
)


def mask_pii(text: str) -> tuple[str, list[str]]:
    """Return the masked text and the kinds of PII found (never the values)."""
    found: list[str] = []
    for kind, marker, pattern, is_valid in PII_RULES:

        def replace(
            match: re.Match[str],
            kind: str = kind,
            marker: str = marker,
            is_valid: Callable[[str], bool] | None = is_valid,
        ) -> str:
            if is_valid and not is_valid(match.group()):
                return match.group()
            if kind not in found:
                found.append(kind)
            return marker

        text = pattern.sub(replace, text)
    return text, found


def check_input(text: str) -> tuple[bool, str, list[str]]:
    """Return (is_allowed, cleaned_text, notes).

    Deliberately not traced: its input is the raw message, and the point of masking is
    that raw PII never leaves the process.
    """
    normalized = unicodedata.normalize("NFKC", text)
    normalized = "".join(
        c for c in normalized if c in "\n\t" or unicodedata.category(c) not in ("Cc", "Cf")
    ).strip()
    if is_injection(normalized):
        return False, "", ["possible prompt injection"]
    masked, kinds = mask_pii(normalized)
    return True, masked, [f"personal data masked: {', '.join(kinds)}"] if kinds else []


def filter_output(text: str) -> str:
    """Mask PII and anything shaped like an API key in model output."""
    return SECRET_PATTERN.sub("[SECRET REDACTED]", mask_pii(text)[0])
