# Agent Long-Term Memory System

Agent memory with learning, reflection and adaptation, usable on its own.

- Episode storage in SQLite with semantic search (ChromaDB or sqlite-vec)
- Working, short-term and long-term tiers, with consolidation and forgetting
- Pattern learning via HDBSCAN, LLM-based reflection
- Strategy adaptation and analogies across domains
- Deduplication that reinforces repeated memories
- An agent-facing API (`MemoryTools`) and a CLI

## Quick Start

Requires Python 3.10+.

```bash
pip install -e ".[full,dev,cli]"
python -m pytest tests/ -v
python example_usage.py            # uses mock embeddings
python -m agent_memory.memory_cli health
```

The base install needs only numpy. Add what you use:

| Extra | Adds |
|-------|------|
| `chromadb` | Default vector backend |
| `sqlite-vec` | Lighter backend, `MemoryStore(backend="sqlite-vec")` |
| `clustering` | HDBSCAN, for consolidation into patterns |
| `llama-cpp` | Local embeddings and LLM |
| `full` | `chromadb`, `clustering` and `llama-cpp` |

Real use needs an embedding model — see "Getting an Embedding Model" below.

## Usage

### Basic Example

```python
from agent_memory.embeddings import EmbeddingGenerator
from agent_memory.memory_store import MemoryStore

# Initialize (with real model)
embedding_gen = EmbeddingGenerator(model_path="path/to/model.gguf")
memory_store = MemoryStore(embedding_generator=embedding_gen)

# Store an episode
episode_id = memory_store.store_episode(
    context="User asked about Python decorators",
    action="Explained with examples and use cases",
    outcome="User understood and applied successfully",
    success_score=0.9,
    tags=["python", "teaching", "decorators"]
)

# Semantic search
results = memory_store.retrieve_episodes(
    query="How do Python decorators work?",
    limit=5
)

for episode, similarity in results:
    print(f"Similarity: {similarity:.2f}")
    print(f"Context: {episode.context}")
    print(f"Action: {episode.action}")
    print()

# Get recent episodes
recent = memory_store.get_recent_episodes(hours=24, limit=10)

# Statistics
stats = memory_store.get_stats()
print(f"Total episodes: {stats['total_episodes']}")
print(f"Average success: {stats['average_success_score']}")
```

### Tag-Based Querying (SQLite JSON)

The system uses SQLite's native JSON functions for efficient tag querying:

```python
# Find episodes by single tag
python_episodes = memory_store.get_episodes_by_tag("python")

# Find episodes with ANY of the specified tags
episodes = memory_store.get_episodes_by_tags(
    ["python", "javascript"],
    match_all=False
)

# Find episodes with ALL specified tags
advanced_python = memory_store.get_episodes_by_tags(
    ["python", "advanced"],
    match_all=True
)

# Get all tags with usage counts
tags = memory_store.get_all_tags()
for tag, count in tags:
    print(f"{tag}: {count} episodes")
```

**Benefits of JSON storage:**
- ✅ SQL-level tag filtering (no need to load all episodes)
- ✅ Automatic JSON validation via CHECK constraint
- ✅ Efficient indexing for tag searches
- ✅ Support for complex queries (AND/OR combinations)

See `example_tag_queries.py` for a complete demonstration.

## Running Tests

```bash
python -m pytest tests/ -v
```

## Architecture

### Storage Layers

1. **SQLite**: Structured data (episodes, metadata, timestamps)
2. **ChromaDB or sqlite-vec**: Vector embeddings for semantic search
3. **Embedding Generator**: llama.cpp interface for text→vector

### Key Components

- **`Episode`**: Data class representing a single memory
- **`MemoryStore`**: Main interface for storage/retrieval
- **`EmbeddingGenerator`**: Wrapper around llama.cpp embeddings

### Design Principles

- **Local-first**: No external API dependencies
- **Incremental**: Each phase builds on previous
- **Educational**: Well-commented, clear design decisions
- **Practical**: Focus on working implementations

## Configuration

`python -m agent_memory.memory_cli config-create` writes a default file. The main paths:

```yaml
memory:
  embedding_model: "path/to/model.gguf"
  llm_model: "path/to/llm.gguf"
  vector_store_path: "./data/memory_vectors"
  sqlite_path: "./data/agent_memory.db"
```

## Getting an Embedding Model

For production use, download a GGUF embedding model:

```bash
# Example: Using Nomic Embed
# Download from HuggingFace and convert to GGUF if needed

# Or use any embedding model supported by llama.cpp
```

Common choices:
- **all-MiniLM-L6-v2**: Small, fast (384 dims)
- **bge-small-en**: Good balance (384 dims)
- **nomic-embed-text**: High quality (768 dims)

## Development

### Adding New Features

1. Update schema in `agent_memory/schema.sql` if needed
2. Add functionality to relevant module
3. Write tests in `tests/`
4. Update documentation

### Running in Development

```python
# Use mock embeddings for fast iteration
from agent_memory.memory_store import MemoryStore

class MockGenerator:
    def generate_embedding(self, text, use_cache=True):
        import numpy as np
        np.random.seed(hash(text) % (2**32))
        emb = np.random.randn(384).astype(np.float32)
        return emb / np.linalg.norm(emb)

store = MemoryStore(embedding_generator=MockGenerator())
```

## Troubleshooting

### "Model not loaded" error
- Make sure you call `load_model()` or pass `model_path` to `EmbeddingGenerator`
- For testing, use the mock generator (see example_usage.py)

### ChromaDB warnings
- Telemetry disabled by default in Settings
- Vector store created automatically in `data/memory_vectors/`

### Performance issues
- Ensure you're using appropriate embedding model size
- Check retrieval latency with performance tests
- Consider adjusting `n_ctx` parameter for embeddings

## Contributing

This is a learning project! Feel free to:
- Experiment with different designs
- Add new features
- Improve performance or code quality
- Add more comprehensive tests

## License

MIT (or whatever you prefer)

## Resources

- **llama.cpp**: https://github.com/ggerganov/llama.cpp
- **ChromaDB**: https://www.trychroma.com/
- **Roadmap**: See `CLAUDE.md` for complete project plan
