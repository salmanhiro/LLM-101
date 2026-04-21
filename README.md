# LLM Theories — Practical Notebooks

A hands-on series exploring the three fundamental approaches to improving LLM performance, progressing from the simplest to the most resource-intensive.

```
Level 1 → Prompt Engineering   (zero-shot → few-shot → chain-of-thought → ReAct)
Level 2 → RAG                  (chunking → retrieval → reranking → hybrid search)
Level 3 → Fine-Tuning          (LoRA / QLoRA → supervised FT → RLHF)
```

---

## Notebooks

| # | Notebook | Description |
|---|----------|-------------|
| 1 | [01_prompt_engineering.ipynb](01_prompt_engineering.ipynb) | Core prompting patterns using LangChain + Ollama |
| 2 | [02_rag.ipynb](02_rag.ipynb) | 9 RAG techniques with LangChain, LlamaIndex + Ollama |
| 3 | [03_fine_tuning.ipynb](03_fine_tuning.ipynb) | LoRA/QLoRA fine-tuning with Hugging Face + evaluation |

---

## Stack

| Tool | Role |
|------|------|
| [Ollama](https://ollama.com) | Local LLM & embedding server |
| [LangChain](https://python.langchain.com) | Chains, prompt templates, agents |
| [LlamaIndex](https://www.llamaindex.ai) | Advanced RAG pipelines |
| [ChromaDB](https://www.trychroma.com) | Local vector store |
| [Hugging Face](https://huggingface.co) | Fine-tuning, datasets, PEFT |

---

## Setup

### 1. Install Ollama and pull models

```bash
# Install: https://ollama.com/download
ollama pull llama3.2
ollama pull nomic-embed-text   # for embeddings
```

### 2. Create Python environment

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Launch Jupyter

```bash
jupyter lab
```

---

## requirements.txt

```
# Core
langchain>=0.3
langchain-community>=0.3
langchain-ollama>=0.2
langchain-chroma>=0.1
llama-index>=0.11
llama-index-llms-ollama>=0.4
llama-index-embeddings-ollama>=0.4

# Vector stores
chromadb>=0.5

# Fine-tuning
transformers>=4.45
peft>=0.13
datasets>=3.0
trl>=0.11
bitsandbytes>=0.44
accelerate>=1.0

# Utilities
jupyter
ipywidgets
python-dotenv
```

---

## Learning Path

**Start here if you are new:** Notebook 1 (Prompt Engineering) requires only a running Ollama instance — no GPU, no data pipeline.

**Intermediate:** Notebook 2 (RAG) adds a vector store and document retrieval. You will build a local knowledge base and experiment with 9 retrieval techniques.

**Advanced:** Notebook 3 (Fine-Tuning) optionally requires a CUDA GPU for QLoRA. A CPU path is included but is slow — use a small model (e.g., `TinyLlama`).

---

## RAG Techniques Covered (Notebook 2)

1. Text Chunking — fixed-size, semantic, LLM-based
2. Hybrid Search — BM25 + dense vector fusion
3. Metadata Filtering — structured attribute filters
4. Query Rewriting — expansion and intent clarification
5. Reranking — cross-encoder and score-based
6. Autocut — dynamic token trimming
7. Context Distillation — summarization before generation
8. Fine-tuning Embedding Models — contrastive learning overview
9. Putting it all together — full Advanced RAG pipeline
