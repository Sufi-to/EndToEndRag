# EndToEndRag

This project uses Gemini directly through the Google GenAI LangChain integration.

Required environment variables:

- `GOOGLE_API_KEY`
- `LANGSMITH_API_KEY`
- `LANGSMITH_ENDPOINT`
- `LANGSMITH_PROJECT`

Default model configuration:

- `PRIMARY_MODEL=gemini-2.5-flash`
- `FALLBACK_MODEL=gemini-2.5-flash-lite`