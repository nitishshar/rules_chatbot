# Quick Start Guide

## Setup (5 minutes)

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment:**
   - Copy `env.example.txt` to `.env`
   - Edit `.env` and set your `LLM_API_KEY` (or use `LLM_PROVIDER=mock` for testing)

3. **Ingest sample rules:**
   ```bash
   python scripts/ingest_sample_data.py
   ```

4. **Run the application:**
   ```bash
   python -m src.app
   ```

5. **Open your browser:**
   Navigate to `http://localhost:7860`

## First Query

Try asking:
- "How do I validate email addresses?"
- "What are the password requirements?"
- "Show me validation rules for phone numbers"

## Features to Try

- **New Chat**: Start a fresh conversation
- **Chat Sessions**: View and manage multiple chat sessions
- **Clear**: Clear current chat history
- **Refresh**: Refresh the chat sessions list

## Testing Without LLM API

Set in `.env`:
```
LLM_PROVIDER=mock
```

The system will use mock responses for testing without API calls.

## Troubleshooting

- **No rules found**: Run `python scripts/ingest_sample_data.py` first
- **ChromaDB errors**: Ensure `./data/storage` directory exists and is writable
- **LLM errors**: Check API key and provider settings in `.env`

## Next Steps

- Add your own rules to `data/raw/sample_rules.json` and re-ingest
- Customize prompts in `src/prompt_builder.py`
- Adjust retrieval settings in `.env` (RETRIEVAL_TOP_K, etc.)

