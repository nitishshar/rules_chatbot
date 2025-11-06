# Rules Chatbot System

A production-ready chatbot system for querying business rules using Gradio UI, sentence-transformers for embeddings, and ChromaDB for vector storage. The system is modular, maintainable, and follows best practices.

## Features

- **Semantic Search**: Find relevant business rules using natural language queries
- **Vector Storage**: ChromaDB for efficient similarity search
- **Chat Interface**: Interactive Gradio UI with chat history management
- **LLM Integration**: Support for OpenAI, Anthropic, or local models
- **Modular Architecture**: Well-organized, maintainable codebase
- **Data Validation**: Pydantic models for type-safe rule objects
- **Session Management**: Persistent chat history with multiple sessions
- **Hybrid Search**: Combines semantic and metadata filtering

## Project Structure

```
project_root/
├── src/
│   ├── __init__.py
│   ├── config.py              # Configuration management
│   ├── data_models.py         # Pydantic models for rule objects
│   ├── embedding_service.py   # Sentence transformer wrapper
│   ├── vector_store.py        # ChromaDB operations
│   ├── ingestion.py           # Data ingestion module
│   ├── retrieval.py           # Search and retrieval logic
│   ├── prompt_builder.py      # LLM prompt construction
│   ├── chat_manager.py        # Chat history and session management
│   └── app.py                 # Gradio UI application
├── data/
│   ├── raw/                   # Sample JSON rules
│   └── storage/               # ChromaDB persistence
├── tests/
│   ├── test_ingestion.py
│   ├── test_retrieval.py
│   └── test_chat_manager.py
├── requirements.txt
├── .env.example
└── README.md
```

## Installation

1. **Clone the repository** (if applicable) or navigate to the project directory.

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and configure your settings, especially:
   - `LLM_API_KEY`: Your OpenAI or Anthropic API key
   - `LLM_PROVIDER`: Choose "openai", "anthropic", or "mock" for testing
   - `EMBEDDING_MODEL_NAME`: Embedding model (default: "all-MiniLM-L6-v2")

4. **Ingest sample rules** (optional):
   ```python
   from src.ingestion import ingest_rules
   import json
   
   with open('data/raw/sample_rules.json', 'r') as f:
       rules = json.load(f)
   
   result = ingest_rules(rules)
   print(f"Ingested {result['success_count']} rules")
   ```

## Usage

### Running the Application

Start the Gradio UI:
```bash
python -m src.app
```

Or from Python:
```python
from src.app import main
main()
```

The application will be available at `http://localhost:7860`.

### Ingesting Rules

```python
from src.ingestion import ingest_rules

rules = [
    {
        "rule_name": "Email Validation",
        "rule_text": "Email must be valid format",
        "applicable_versions": ["v1", "v2"],
        "mand_ind": "Y",
        "phy_data_type": "VARCHAR",
        "response": {"sql": "SELECT * FROM users WHERE email IS NOT NULL"},
        "valid_values": None,
        "mand_cond": "email_required = true"
    }
]

result = ingest_rules(rules)
print(result)
```

### Querying Rules

```python
from src.retrieval import search_rules

# Simple search
results = search_rules("How do I validate email addresses?", top_k=5)

# Search with filters
results = search_rules(
    "email validation",
    filters={"mand_ind": "Y", "phy_data_type": "VARCHAR"},
    top_k=3
)

for result in results:
    print(f"{result.rule.rule_name}: {result.score:.2%}")
    print(f"SQL: {result.rule.response.get('sql')}")
```

### Using Chat Manager

```python
from src.chat_manager import chat_manager

# Create a new session
session_id = chat_manager.create_chat_session("My Chat")

# Add messages
chat_manager.add_message(session_id, "user", "What are the email validation rules?")
chat_manager.add_message(session_id, "assistant", "Here are the email validation rules...")

# Get history
history = chat_manager.get_chat_history(session_id)

# List all chats
chats = chat_manager.list_all_chats()
```

## Configuration

All configuration is managed through environment variables. See `.env.example` for all available options.

### Key Settings

- **ChromaDB**: `CHROMA_DB_PATH` - Path to ChromaDB storage
- **Embeddings**: `EMBEDDING_MODEL_NAME` - Sentence transformer model
- **LLM**: `LLM_API_KEY`, `LLM_PROVIDER`, `LLM_MODEL_NAME`
- **Retrieval**: `RETRIEVAL_TOP_K` - Number of results to return
- **Chat**: `CHAT_HISTORY_LIMIT` - Max messages per session

## Testing

Run tests with pytest:
```bash
pytest tests/
```

Run specific test files:
```bash
pytest tests/test_ingestion.py
pytest tests/test_retrieval.py
pytest tests/test_chat_manager.py
```

## Data Models

### Rule Model

Required fields:
- `rule_name`: Name of the rule
- `rule_text`: Description or text
- `applicable_versions`: List of applicable versions
- `mand_ind`: Mandatory indicator (Y/N)
- `phy_data_type`: Physical data type
- `response`: Dictionary containing SQL or other data

Optional fields:
- `valid_values`: List of valid values
- `mand_cond`: Mandatory condition
- `category`: Rule category
- `priority`: Rule priority
- `tags`: Tags for categorization

## Architecture

### Modules

1. **config.py**: Centralized configuration using pydantic-settings
2. **data_models.py**: Pydantic models with validation
3. **embedding_service.py**: Sentence-transformers wrapper with singleton pattern
4. **vector_store.py**: ChromaDB operations and collection management
5. **ingestion.py**: Rule validation and batch ingestion
6. **retrieval.py**: Semantic search with metadata filtering
7. **prompt_builder.py**: Dynamic prompt construction for LLMs
8. **chat_manager.py**: Thread-safe chat session management
9. **app.py**: Gradio UI with session management

### Best Practices

- ✅ Type hints throughout
- ✅ Comprehensive error handling
- ✅ Logging with appropriate levels
- ✅ Docstrings for all functions
- ✅ Environment variable configuration
- ✅ Dependency injection
- ✅ Thread-safe operations
- ✅ Input validation and sanitization

## Performance Considerations

- **Lazy Loading**: Embedding models loaded on first use
- **Batch Processing**: Rules ingested in configurable batches
- **Caching**: Embedding service uses singleton pattern
- **Connection Pooling**: ChromaDB handles connections efficiently
- **Async Ready**: Architecture supports async operations

## Security

- Input validation on all user queries
- Query length limits
- Sanitized data before database operations
- Secure storage of API keys via environment variables
- No hardcoded credentials

## Troubleshooting

### ChromaDB Issues
- Ensure `CHROMA_DB_PATH` directory is writable
- Check disk space for vector storage

### Embedding Model Issues
- First run downloads the model (may take time)
- Ensure sufficient memory for model loading
- Check internet connection for model download

### LLM API Issues
- Verify API key is set correctly
- Check API quota/limits
- Use `LLM_PROVIDER=mock` for testing without API

## License

This project is provided as-is for internal use.

## Contributing

1. Follow PEP 8 style guidelines
2. Add type hints to all functions
3. Include docstrings
4. Write tests for new features
5. Update documentation as needed

