# Production RAG System

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=flat-square&logo=langchain&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-FF6B35?style=flat-square&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-FFD21E?style=flat-square&logo=huggingface&logoColor=black)

> **Retrieval-Augmented Generation (RAG) system for technical documentation Q&A** — Grounds LLM responses in your own documents to eliminate hallucinations and enable private knowledge querying.

---

## 🎯 Overview

This project implements a **production-ready RAG pipeline** for question-answering over custom document collections. Instead of relying on an LLM's frozen training data, the system retrieves semantically relevant document chunks at query time and feeds them as context — grounding every answer in actual source material with citations.


---

## 📚 Learning Objectives

- [x] Understand Retrieval-Augmented Generation architecture end-to-end
- [x] Implement vector databases for semantic search (ChromaDB)
- [x] Master chunking strategies for document preprocessing
- [x] Build a query optimization pipeline (hybrid search + re-ranking)

---

## 🗂️ Repository Structure

```
RAG-System/
├── README.md
├── requirements.txt
├── rag_system.py              # Main RAG pipeline (core system) 
├── documents/                 # Knowledge base documents
│   └── ...                    # Add your own .txt / .pdf / .md files
├── chroma_db/                 # Persisted vector database (auto-generated)
```

---

## 📖 System Components

### 1. Document Processor
**Status**: ✅ Complete

**Objective**: Load and chunk raw documents into semantically coherent pieces for embedding.

**Approach**:
- Supports `.txt`, `.pdf`, and `.md` file formats via LangChain document loaders
- Recursive character text splitting with configurable `CHUNK_SIZE` (default: 500) and `CHUNK_OVERLAP` (default: 50)
- Splits on paragraph → line → sentence → word boundaries to preserve context

**Key Design Decision**: Recursive splitting over fixed-size splitting — avoids mid-sentence cuts that destroy semantic context.

---

### 2. Vector Store Manager
**Status**: ✅ Complete

**Objective**: Embed document chunks and persist them in a searchable vector database.

**Approach**:
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2` (384-dim, fast, free)
- Vector store: ChromaDB with local persistence

---

### 3. RAG Query System
**Status**: ✅ Complete

**Objective**: Answer user questions by retrieving relevant chunks and generating grounded responses.

**Approach**:
- Retriever: cosine similarity search over ChromaDB (top-k = 4)
- Returns answer + source document citations on every query

---

### 4. Advanced Retrieval (Hybrid Search + Re-ranking)
**Status**: ✅ Complete

**Objective**: Improve retrieval precision beyond basic vector similarity.

**Approach**:
- **Hybrid search**: Combines dense vector search (semantic) with sparse BM25 (keyword matching)
- **Re-ranking**: Two-pass retrieval — fast top-20 retrieval, then `cross-encoder/ms-marco-MiniLM-L-6-v2` reranks to top-5
- **Result**: Handles synonyms/paraphrasing AND exact keyword matching simultaneously

---

### Example Output

```
❓ Question: "What's the difference between RNN and LSTM?"

Without RAG:
→ "RNNs are neural networks for sequences..." [generic, may hallucinate]

With RAG:
→ "According to your notes, the key difference is the cell state mechanism
   in LSTM that solves the vanishing gradient problem through its three
   gating functions: forget, input, and output gates."

📚 Sources (4 chunks):
  1. documents/lstm.txt
  2. documents/transfer_learning.txt
```

---

## 🧠 Key Concepts

### RAG Architecture

```
INDEXING (One-time):
  Documents → Chunk → Embed → Store in Vector DB

RETRIEVAL (Per query):
  Query → Embed → Cosine Similarity Search → Top-K Chunks

GENERATION (Per query):
  Retrieved Chunks + Query → LLM Prompt → Grounded Answer + Citations
```

### Why RAG Beats Fine-tuning for Knowledge Tasks
- **No retraining needed** — add docs without touching the model
- **Up-to-date** — index new documents instantly
- **Transparent** — every answer has traceable source citations
- **Cost-effective** — no GPU training required for updates

### Chunking Strategies
- **Fixed-size**: Simple, but risks mid-sentence splits
- **Recursive splitting**: Respects paragraph → sentence hierarchy ✅ (used here)
- **Semantic chunking**: Embedding-based boundary detection (highest quality, more complex)

### Practical Insights
- Chunk overlap (50 chars) preserves cross-boundary context
- `temperature=0.0` for deterministic, factual answers
- Cache embeddings with `@lru_cache` to avoid redundant computation
- Batch embed documents (not one-by-one) for 5–10x speed improvement

---

## 🛠️ Tech Stack

| Category | Tool |
|----------|------|
| Language | Python 3.9+ |
| RAG Framework | LangChain |
| Vector Database | ChromaDB |
| Embedding Model | sentence-transformers (`all-MiniLM-L6-v2`) |
| LLM (local) | HuggingFace Transformers (`flan-t5-base`) |
| LLM (cloud) | OpenAI (`gpt-3.5-turbo`) |
| Re-ranking | sentence-transformers CrossEncoder |
| Document Loading | LangChain loaders (PDF, TXT, Markdown) |

---

## 🚀 Getting Started

### Prerequisites

```bash
python >= 3.9
```

### Installation

```bash
# Clone the repository
git clone https://github.com/aatif-pathan001/RAG-System.git
cd RAG-System

# Install dependencies
pip install -r requirements.txt
```

**requirements.txt**:
```
langchain
chromadb
sentence-transformers
openai
tiktoken
transformers
torch
```
---
### Configuration

Key parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CHUNK_SIZE` | `500` | Characters per document chunk |
| `CHUNK_OVERLAP` | `50` | Overlap between adjacent chunks |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | HuggingFace embedding model |
| `TOP_K` | `4` | Number of chunks retrieved per query |
| `LLM_MODEL` | `gpt-3.5-turbo` | OpenAI model (if `--openai` flag used) |
| `TEMPERATURE` | `0.0` | LLM temperature (0 = deterministic) |

---

## 📚 Resources

### Theory
- [Retrieval-Augmented Generation (RAG) — Original Paper (Lewis et al., 2020)](https://arxiv.org/abs/2005.11401)
- [LangChain RAG Documentation](https://python.langchain.com/docs/use_cases/question_answering/)
- [ChromaDB Documentation](https://docs.trychroma.com/)

### Embedding Models
- [Sentence Transformers — SBERT](https://www.sbert.net/)
- [MTEB Leaderboard — Embedding Model Benchmarks](https://huggingface.co/spaces/mteb/leaderboard)

### Advanced Techniques
- [Hybrid Search with BM25 + Dense Retrieval](https://www.pinecone.io/learn/hybrid-search-intro/)
- [Re-ranking with Cross-Encoders](https://www.sbert.net/examples/applications/cross-encoder/README.html)

---

## 🤝 Connect

This project is part of my **12-Week ML Engineering Bootcamp**.
- **GitHub**: [@aatif-pathan001](https://github.com/aatif-pathan001)
- **Medium**: [@aatifkhanjodhpur](https://medium.com/@aatifkhanjodhpur)

---

**Author**: Aatif Khan Pathan  
**Built**: Week 2, Day 12 — February 2026  
