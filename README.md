# Chunking Agentic RAG System

A Python-based Retrieval-Augmented Generation (RAG) system that combines document chunking, relevance grading, query rewriting, and web search to provide robust, context-aware answers. The system uses LangChain, Ollama, and ChromaDB for advanced retrieval and answer generation.

---

## Features
- Loads and chunks web documents for vector search
- Grades the relevance of retrieved documents to the user query
- Rewrites queries for optimal content generation
- Falls back to web search if retrieved documents are not relevant
- Generates answers using LLMs with optimized queries and relevant context
- Interactive CLI for asking questions and viewing answers

---

## Architecture Diagram

```mermaid
flowchart TD
    A["User Query"] --> B["Retrieve Documents (ChromaDB)"]
    B --> C{Relevant?}
    C -- Yes --> D["Rewrite Query (LLM)"]
    C -- No --> E["Web Search"]
    E --> D
    D --> F["Generate Answer (LLM)"]
    F --> G["Answer"]
```

---

## Requirements
- Python 3.8+
- [colorama](https://pypi.org/project/colorama/)
- [langchain](https://python.langchain.com/)
- [ChromaDB](https://www.trychroma.com/)
- [Ollama](https://ollama.com/) (for local LLM/embeddings)
- [python-dotenv](https://pypi.org/project/python-dotenv/)
- [bs4](https://pypi.org/project/beautifulsoup4/)

Install dependencies:
```bash
pip install colorama langchain langchain-openai langchain-community langchain-ollama chromadb python-dotenv beautifulsoup4
```

---

## Usage

1. Ensure Ollama is running locally and supports the required models (e.g., qwen3, mxbai-embed-large).
2. Run the main script:
   ```bash
   python main.py
   ```
3. Follow the CLI prompts to ask questions and view answers.

---

## Notes
- The system loads and indexes content from several LangChain blog posts for demonstration.
- If retrieved documents are not relevant, the system automatically performs a web search.
- Query rewriting and answer generation use LLMs via Ollama.

---

## License
MIT License
