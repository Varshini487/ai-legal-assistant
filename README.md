# ⚖️ AI Legal Assistant

A **Retrieval-Augmented Generation (RAG) system** that answers legal questions and generates contract clauses by searching through case law and contract templates.

## 🧠 How It Works

1. **Knowledge Base** — contract templates, case summaries, precedents (uploaded PDFs)
2. **Embedding** — documents chunked and embedded using Sentence-Transformers
3. **Query Processing** — user question is embedded
4. **Retrieval** — FAISS finds top-K relevant clauses/cases (cosine similarity)
5. **Generation** — LLM synthesizes answer grounded in retrieved documents
6. **Output** — drafted clause or legal opinion with citations

## Tech Stack
- **LangChain** – orchestration
- **Sentence-Transformers / OpenAI Ada** – embeddings
- **FAISS** – vector search
- **OpenAI GPT-4 / Claude** – text generation
- **Streamlit** – interactive UI

## 🚀 Getting Started
```bash
git clone https://github.com/Varshini487/ai-legal-assistant
cd ai-legal-assistant
pip install -r requirements.txt
streamlit run app.py
```

## 💡 Use Cases
- Solo practitioners & small law firms research precedent quickly
- In-house legal teams draft standard clauses faster
- Contract review automation (flag risky terms)
- Legal education (students explore case law interactively)
