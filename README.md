# Enterprise AI assistant — fine-tuned extraction, RAG, and agents

End-to-end portfolio project: **LoRA fine-tuning** (Llama 3.1 8B on Google Colab) for structured JSON extraction from HR/IT-style text, plus a **local RAG** layer (ChromaDB + sentence embeddings), a **LangGraph** router (RAG vs. tool/action paths), **human-in-the-loop** approval before side effects, and **DeepEval** metrics (faithfulness, answer relevancy) with an LLM judge.

## Why this repo exists

It demonstrates a realistic slice of **LLM product work**: synthetic data design (including `null` for missing fields to reduce hallucination), supervised fine-tuning, serving behind an API, grounding with retrieval, agent orchestration, safety gates, and automated evaluation — not just a single notebook that calls `chat.completions`.

## Tech stack

| Area | Choice |
|------|--------|
| Model | Meta Llama 3.1 8B Instruct + LoRA (Unsloth / PEFT on Colab) |
| Vectors | ChromaDB + `all-MiniLM-L6-v2` |
| Agent | LangGraph (router, RAG node, SQLite tool path, HITL interrupt) |
| Evaluation | DeepEval + OpenAI-compatible judge (`OPENAI_API_KEY`) |

## Repository layout

| Path | Role |
|------|------|
| `notebooks/fine_tune_notebook.ipynb` | Train / export adapter (Colab + GPU) |
| `notebooks/inference_api_notebook.ipynb` | FastAPI + ngrok for `/extract`, `/route`, `/action_args` |
| `generate_dataset.py` | Synthetic ChatML/JSONL dataset |
| `data/training_data.jsonl` | Training examples |
| `setup_vectordb.py` | Build `chroma_db/` from policy text |
| `rag_chain.py` | Retrieve → augment prompt → call Colab API |
| `agent_router.py` | LangGraph app (RAG + action + HITL) |
| `tools.py` | SQLite `orders.db` for demo order lookup |
| `evaluation_test.py` | Golden-set evaluation via DeepEval |
| `CONTEXT.md` | Full phase-by-phase design and decisions |

Large artifacts (LoRA zips, Hugging Face caches) are **not** committed; `.gitignore` excludes them.

## Quick start (local CPU)

```bash
cd ai-master-project
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python setup_vectordb.py    # creates chroma_db/
python tools.py             # creates orders.db with sample rows
```

Set your Colab/ngrok base URL in `rag_chain.py` (`NGROK_URL`) so local scripts can reach the inference notebook’s API.

For evaluation with DeepEval’s default judge:

```bash
cp .env.example .env
# Edit .env and set OPENAI_API_KEY
export OPENAI_API_KEY=...   # or use a shell that loads .env
python evaluation_test.py
```

Optional: copy `PRIVATE_NOTES.example.txt` to `PRIVATE_NOTES.txt` for local-only reminders (ngrok URLs, talking points). **`PRIVATE_NOTES.txt` is gitignored.**

## Documentation

- **`README.md`** (this file): orientation and setup.
- **`CONTEXT.md`**: detailed narrative — data schema, training hyperparameters, API design, HITL semantics, evaluation setup, known issues, and next steps.

## CI

GitHub Actions runs a **syntax check** (`py_compile`) on the main Python modules on push/PR — no API keys required.

## License

MIT — see [LICENSE](LICENSE).
