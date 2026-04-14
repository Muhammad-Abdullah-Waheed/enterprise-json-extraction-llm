# Master AI Project -- Full Context Document

**Last updated:** April 14, 2026  
**Purpose:** This document captures everything done in this project so that any future chat session has full context to continue from where we left off.

---

## Project Goal

Fine-tune an open-source LLM (Llama 3.1 8B) to extract structured JSON from unstructured company text (HR requests, IT tickets, expenses, etc.), then serve it as a REST API for demo/integration purposes.

**Agent layer (local):** An **agentic LangGraph router** switches between **RAG** (policy knowledge from ChromaDB + `/extract`) and **ACTION** (order lookup via `/action_args` + SQLite). **Human-in-the-loop** (Phase 7) pauses before executing the action path until the operator approves in the terminal. **LLMOps / evaluation** (Phase 8): `evaluation_test.py` runs a golden dataset through DeepEval (**Faithfulness**, **Answer Relevancy**) using an API-based judge model.

## Hardware Constraints

- **Local machine:** Linux, 7.2 GB RAM, 12 CPU cores, NO NVIDIA GPU, NO CUDA
- **Training/inference:** Google Colab free tier (T4 GPU, 15 GB VRAM)
- **Budget:** Zero. Everything must use free tools and services.

---

## What Has Been Completed

### Phase 1: Data Engineering (DONE)

**File:** `generate_dataset.py` (723 lines)
**Output:** `data/training_data.jsonl` (500 examples, 421 KB)

What it does:
- Generates synthetic training data for instruction fine-tuning
- Uses template-based generation with random sampling from vocabulary pools
- 5 categories: PTO requests, IT support tickets, expense reports, onboarding, meeting scheduling
- 10 generators: 5 "complete" (all fields present) + 5 "partial" (1-2 fields intentionally missing)
- 50/50 split: 250 complete examples + 250 partial examples
- Partial examples teach the model to output `null` instead of hallucinating missing fields
- Output format: ChatML (messages array with system/user/assistant roles)
- Deterministic: `random.seed(42)` for reproducibility

System prompt used in all examples:
```
You are a data extraction assistant. Your job is to read unstructured text and extract the relevant information into a structured JSON object. Return ONLY valid JSON with no additional commentary. If a field's value is not explicitly stated in the text, set it to null. NEVER guess or invent information that is not present in the input.
```

JSON schemas per category:
- **PTO:** request_type, employee_name, employee_id, department, days_requested, start_date, reason
- **IT_Support:** request_type, ticket_id, employee_name, employee_id, department, issue_description, category, priority
- **Expense:** request_type, employee_name, employee_id, department, amount, currency, expense_category, description, date
- **Onboarding:** request_type, employee_name, employee_id, department, role, start_date, manager, work_arrangement
- **Meeting:** request_type, organizer, department, meeting_type, date, time, duration_minutes, location, num_attendees

### Phase 3: Model Loading + LoRA (DONE)

**File:** `notebooks/fine_tune_notebook.ipynb` (runs on Google Colab with T4 GPU)

Configuration used:
- **Base model:** `unsloth/Meta-Llama-3.1-8B-Instruct`
- **Quantization:** 4-bit NF4 via bitsandbytes (~5 GB VRAM)
- **LoRA rank:** 16
- **LoRA alpha:** 16
- **LoRA target modules:** q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
- **LoRA dropout:** 0
- **Gradient checkpointing:** "unsloth" mode
- **Trainable parameters:** ~1% of 8B total

### Phase 4: Training (DONE)

Hyperparameters used:
- **Batch size:** 2
- **Gradient accumulation:** 4 (effective batch size = 8)
- **Epochs:** 3
- **Learning rate:** 2e-4
- **LR scheduler:** linear
- **Warmup steps:** 5
- **Weight decay:** 0.01
- **Optimizer:** adamw_8bit
- **Precision:** fp16/bf16 (auto-detected)
- **Seed:** 42

Training results (first training run with 200 examples, before partial data was added):
- **Starting loss:** 2.8448
- **Final loss:** 0.1738
- **Loss reduction:** 93.9%
- **Training time:** ~20-25 minutes on T4

NOTE: After adding partial examples (null fields), the dataset grew to 500 examples and needs to be RE-TRAINED. The adapter exported from the earlier run was trained on the old 200-example dataset WITHOUT null handling. The new 500-example dataset is ready in `data/training_data.jsonl`.

### Phase 5: Inference + Export (DONE)

- Model tested on 4 unseen inputs -- produced valid JSON
- LoRA adapter exported as a zip (~151 MB; store on Google Drive or Hugging Face — not committed to git)
- Contains: adapter_model.safetensors (160 MB), adapter_config.json, tokenizer files, chat_template.jinja
- Adapter stored in Google Drive for fast access from Colab

### Serving via API + ngrok (DONE)

**File:** `notebooks/inference_api_notebook.ipynb` (runs on Google Colab with T4 GPU)

How it works:
1. Mounts Google Drive (adapter zip is stored there)
2. Extracts adapter from zip
3. Loads base Llama 3.1 8B in 4-bit
4. Attaches LoRA adapter via `PeftModel.from_pretrained()`
5. Runs sanity test
6. Starts FastAPI server on port 8000
7. Creates ngrok tunnel for public internet access

API endpoint:
```
POST /extract
Body: {"text": "...unstructured text..."}
Response: {"success": true, "data": {...extracted JSON...}, "raw": "..."}
```

Known issue: ngrok URL prints as `NgrokTunnel: "url" -> "http://localhost:8000"` instead of clean URL. Cosmetic only, API works fine.

---

### Phase 4.1: RAG Vector Database Setup (DONE)

**File:** `setup_vectordb.py` (runs locally, no GPU needed)
**Output:** `chroma_db/` directory (persistent vector database on disk)
**Dependencies:** chromadb, sentence-transformers

What it does:
- Stores 5 company policy documents (PTO, IT Hardware, Expense, Onboarding, Security) in ChromaDB
- Each document is embedded into a 384-dimensional vector using `all-MiniLM-L6-v2`
- Similarity search tested: "I need a new laptop" correctly retrieves IT Hardware policy even though the word "laptop" barely appears in the policy (it says "computing equipment")
- Database persists on disk at `chroma_db/`, reusable by other scripts

Tools:
- **ChromaDB:** Local file-based vector database (like SQLite for vectors), uses HNSW index
- **all-MiniLM-L6-v2:** Open-source embedding model from HuggingFace (free, runs on CPU, 80 MB)

### Phase 4.2: RAG Chain -- Bridge to LLM API (DONE)

**File:** `rag_chain.py` (runs locally, calls Colab API over internet)

The "bridge" that connects the local vector database to the cloud LLM:
1. User types a question in the terminal
2. ChromaDB retrieves the most relevant policy document
3. Policy + question are combined into an "augmented prompt"
4. Augmented prompt is sent via HTTP POST to the Colab ngrok endpoint
5. LLM returns structured JSON grounded in the actual policy

**Business value (why this matters):**
- **Privacy:** Company policies stay in local ChromaDB; only the augmented prompt crosses the wire to Colab.
- **Structured JSON:** Fine-tuned model outputs predictable fields for downstream apps.
- **Hallucination mitigation:** RAG grounds answers in retrieved policy text; training data also teaches `null` for missing fields.

---

### Phase 5.1 (Agent Layer): LangGraph Router Skeleton (DONE)

**File:** `agent_router.py` (historical): keyword-only router before LLM integration.

### Phase 5.2 (Agent Layer): LLM Router + RAG in Graph (DONE)

**Files:** `agent_router.py`, `rag_chain.py`, `notebooks/inference_api_notebook.ipynb` (Colab)

**Colab API additions:**
- **`POST /route`** -- Same body as `/extract`: `{"text": "<user message>"}`. Uses a dedicated **router system prompt** so the model outputs JSON `{"route": "RAG"}` or `{"route": "ACTION"}` (classification, not PTO/IT extraction schemas).
- **`POST /extract`** -- Unchanged: RAG augmented prompt → structured extraction JSON.

**Local pipeline:**
1. **Router node** -- `call_route_api()` → `POST {NGROK_URL}/route` → sets `state["route"]`.
2. **RAG node** -- `retrieve_context()` + `build_augmented_prompt()` + `call_llm_api()` → ChromaDB + `POST /extract`. Stores `retrieved_*`, `augmented_prompt`, `rag_llm_response` in state.
3. **Action path** -- **Phase 7:** `action_hitl` (human approval) → **Phase 6:** `action_node` (SQLite + `/action_args`) or `action_cancelled` if the human denies.
4. **Unknown node** -- Router/API failure or invalid LLM route.

**Why `/route` exists:** The extraction model uses a fixed **extraction** system prompt in `/extract`. Routing needs a different instruction (classification buckets), so it is a separate endpoint.

*(Note: Training phases above use "Phase 5" for inference/export; agent steps use 5.1 / 5.2.)*

### Phase 6 (Agent Layer): Action Node, SQLite, and Tool-Style Args (DONE)

**Files:** `tools.py`, `agent_router.py`, `rag_chain.py`, `notebooks/inference_api_notebook.ipynb` (Colab)

**Concept (tool calling without OpenAI tools):** The LLM does not run SQL. It only proposes **structured arguments** (JSON). That is analogous to a **system call** or **REST API**: user space (the model) passes parameters; the kernel or server (our Python + SQLite) performs the privileged or side-effecting work. Here we map a Python function `check_order_status(order_id: int)` to a **JSON schema** the model is trained/prompted to fill: `{"order_id": <int or null>}`. The Colab server exposes **`POST /action_args`** with the same body as `/extract` and `/route`: `{"text": "<user message>"}`. The notebook function `action_args_json()` uses a dedicated system prompt so the model returns only that JSON. Locally, `call_action_args_api()` in `rag_chain.py` parses the response envelope and extracts `data["order_id"]`; `agent_router.action_node` casts to `int` and calls `check_order_status(order_id)`.

**Database:** `orders.db` in the project root (created by `init_orders_database()` in `tools.py` when the graph is built or when `python tools.py` runs). Table `orders` with mock rows (e.g. order IDs **1001–1004**: `order_id`, `customer_name`, `status`, `amount`).

**Colab API addition:**
- **`POST /action_args`** -- Extract `order_id` from natural language for the action path. Response shape matches other endpoints: `{success, data, raw}` where `data` is `{"order_id": number | null}`.

**Data flow (ACTION path, after approval):** User message → **Router** (`/route`) → route `ACTION` → **`action_hitl`** (interrupt; see Phase 7) → if approved, **Action node** calls **`/action_args`** → parse JSON for `order_id` → **`check_order_status`** (SQLite) → results in **`RouterState`**: `action_args_response`, `order_id`, `order_status_result`.

**Operational note:** After pulling changes, re-run the Colab cells that define `action_args_json` and the FastAPI app so `/action_args` is registered; update `NGROK_URL` in `rag_chain.py` to match the live tunnel.

### Phase 7 (Agent Layer): Human-in-the-Loop (HITL) with Breakpoints (DONE)

**Files:** `agent_router.py`

**Agentic router:** The LangGraph agent switches between **RAG** (policy knowledge via Chroma + `/extract`) and **ACTION** (SQL tool path via `/action_args`). Phase 7 adds a **safety gate** before any ACTION side effects.

**Breakpoint / interrupt:** A **breakpoint** is a deliberate pause in graph execution. Here we use LangGraph’s **`interrupt()`** inside the `action_hitl` node (not only `compile(interrupt_before=...)`): the first time the node runs, execution stops and the pending payload is exposed as `__interrupt__` in the invoke result. This is like **process suspension**: the OS saves register/state to a PCB and moves the task to a waiting queue; here the **checkpointer** saves a **checkpoint** (serialized graph state + metadata) so the same **thread_id** can **resume** later. **Resume** uses **`Command(resume="Y"|"N")`**, which supplies the value that `interrupt()` returns when the node is re-entered.

**Checkpointer:** **`MemorySaver`** (`langgraph.checkpoint.memory.MemorySaver`, alias `InMemorySaver`) stores checkpoints in process memory. **Why a database (or durable saver) matters for real HITL:** in-memory state is lost if the process exits; **SQLite-backed** checkpointers (e.g. `langgraph-checkpoint-sqlite` + `SqliteSaver`) persist checkpoints to disk so another process or a later session can resume—essential for production approvals. For local demos, `MemorySaver` is enough.

**Terminal flow:** `invoke_with_hitl()` runs `invoke`; if the result contains `__interrupt__`, it prints the pending action and calls `terminal_approve_or_cancel()` (`input()` for Y/N), then **`invoke(Command(resume=choice), config)`** with the same **`config["configurable"]["thread_id"]`**.

**State:** `hitl_decision` is `Y` or `N`. If `N`, **`action_cancelled`** runs and sets `order_status_result` to a cancellation message (no API/SQL tool calls).

**Persistence caveat:** If you **close the terminal** while waiting on `input()`, the Python process exits: **in-memory checkpoints are gone** unless you use a **durable** checkpointer and a stable `thread_id` stored externally. Conceptually, persistence = ability to reconstruct runnable state from storage after the interpreter stops.

### Phase 8 (LLMOps): Automated Evaluation with DeepEval (DONE)

**Files:** `evaluation_test.py`, `requirements.txt` (adds `deepeval`)

**What this phase does:** A **golden dataset** of five curated inputs (three RAG policy questions, two SQL action requests) is run through the same retrieval and generation paths as production (`rag_chain` + `tools`). Each **actual output** is scored by DeepEval metrics backed by an **LLM judge** (default OpenAI `gpt-4o-mini` via `OPENAI_API_KEY`, overridable with `DEEPEVAL_JUDGE_MODEL`).

**DeepEval (high level):** A framework that implements **G-Eval style** and other metrics by prompting a **separate** evaluator LLM to rate or explain alignment between inputs, outputs, and (for RAG) **retrieval context**. It is **not** a regex matcher; it uses the judge’s language understanding.

**Faithfulness:** Whether the answer is supported by the provided **retrieval context** only (for RAG: Chroma document; for action: the canonical SQLite row text used as grounding). Complements **answer relevancy** (does the output address the user’s question).

**Environment:** `OPENAI_API_KEY` is required for the default judge. `EVAL_MOCK_AGENT=1` skips live Colab calls and uses a short mock string for RAG outputs while still running Chroma retrieval; action rows still use local SQLite. Set `NGROK_URL` in `rag_chain.py` for full end-to-end scoring against the fine-tuned model.

**Why not regex / exact match:** LLM outputs are **non-deterministic** and paraphrased; exact string equality would be **brittle** (like asserting bytecode equality for every build). Automated LLM evaluation is closer to **integration testing** (pipeline + model behavior) than **unit testing** a single pure function—though golden tests can combine both.

---

## What Needs To Be Done Next

### Immediate: Re-train with improved dataset
The current adapter was trained on 200 examples WITHOUT null handling. The updated `generate_dataset.py` produces 500 examples with 50% partial data (null fields). Need to re-run `notebooks/fine_tune_notebook.ipynb` with the new `data/training_data.jsonl` and save the new adapter to Google Drive.

### Next: API Key Authentication
Add Bearer token authentication to the FastAPI server in `notebooks/inference_api_notebook.ipynb`. Design is planned:
- Static API keys stored in a set
- FastAPI dependency that checks `Authorization: Bearer <key>` header
- Returns 401 if missing or invalid
- Same pattern as OpenAI's API authentication

### Next: Hardening for production
API auth on Colab, durable HITL checkpoints, CI wiring for `evaluation_test.py`, optional LangSmith traces.

### Future: Part 2 -- Docker + vLLM (Production Deployment)
Containerize the model with Docker and serve via vLLM for production use:
- Dockerfile using `vllm/vllm-openai:latest` base image
- docker-compose.yml with GPU reservation
- vLLM serves OpenAI-compatible API (`/v1/chat/completions`)
- Requires a machine with NVIDIA GPU (not available currently)
- Any OpenAI SDK client can connect by changing base_url

### Future: HuggingFace Upload
A future optional notebook could merge LoRA into the base model and push to Hugging Face Hub for easier loading; not included in this repo yet.

---

## Known Issues and Learnings

1. **Hallucination problem (discovered and fixed in data):** When input text is missing a field (e.g., no employee ID), the model invents a plausible-looking value instead of returning null. Fixed by adding 250 partial examples where missing fields map to null in the JSON output, and updating the system prompt to explicitly forbid guessing.

2. **Local machine cannot run the model:** No GPU, only 7.2 GB RAM. All training and inference must happen on Google Colab.

3. **Colab timeout:** Free tier disconnects after ~90 minutes of idle time. The ngrok API server dies when Colab disconnects. This is a demo-only limitation.

4. **Upload speed:** Uploading the 151 MB adapter zip from local PC to Colab is slow. Solved by storing the zip in Google Drive and mounting Drive in Colab.

5. **Loss of 0.17 is good:** In the sweet spot (0.1-0.5) for structured extraction. Low enough to have learned the task, high enough to not be pure memorization.

---

## Project File Structure

```
ai-master-project/
├── README.md                        # Quick start and overview for visitors
├── CONTEXT.md                       # Full technical narrative (phases, design notes)
├── .env.example                     # Template for secrets (copy to .env; never commit .env)
├── PRIVATE_NOTES.example.txt        # Template for local-only notes (copy to PRIVATE_NOTES.txt)
├── generate_dataset.py              # Phase 1: synthetic data generator (500 examples)
├── data/
│   └── training_data.jsonl          # Training dataset (500 examples)
├── notebooks/
│   ├── fine_tune_notebook.ipynb     # Phases 3–5: load model, train, test, export (Colab)
│   └── inference_api_notebook.ipynb # Serve model as API via FastAPI + ngrok (Colab)
├── setup_vectordb.py                # Phase 4.1: RAG vector database setup (ChromaDB + embeddings)
├── rag_chain.py                     # Phase 4.2: RAG chain (local Chroma → HTTP → Colab LLM)
├── agent_router.py                  # Phases 5–7: LangGraph router, RAG, action tools, HITL
├── evaluation_test.py               # Phase 8: DeepEval golden-dataset + LLM judge metrics
├── tools.py                         # SQLite order lookup for ACTION path
├── chroma_db/                       # Gitignored; created by setup_vectordb.py
├── orders.db                        # Gitignored; created by tools.init_orders_database()
├── requirements.txt                 # Python dependencies
├── .github/workflows/ci.yml         # Lightweight syntax CI on push
└── .venv/                           # Gitignored local virtual environment
```

---

## Key Concepts Covered

- **ChatML format:** system/user/assistant message structure for instruction fine-tuning
- **JSONL:** one JSON object per line, industry standard for ML datasets
- **4-bit NF4 quantization:** compresses 32 GB model to ~5 GB using bitsandbytes
- **LoRA (Low-Rank Adaptation):** trains ~1% of parameters via matrix decomposition (A x B)
- **SFTTrainer:** HuggingFace's supervised fine-tuning trainer from the trl library
- **Cross-entropy loss:** measures how wrong the model's token predictions are
- **Gradient accumulation:** simulates larger batch sizes without more memory
- **Hallucination:** model inventing data not present in input -- mitigated with partial training examples
- **ngrok tunneling:** exposes local/Colab server to the public internet
- **vLLM:** production inference server with continuous batching and OpenAI-compatible API
- **Docker containerization:** packaging model + runtime into a portable, reproducible unit
- **Embeddings:** converting text into numerical vectors that capture meaning
- **Vector database (ChromaDB):** stores embeddings and retrieves by mathematical similarity
- **RAG (Retrieval-Augmented Generation):** retrieving relevant context before prompting the LLM
- **Cosine similarity:** measuring how "close" two text meanings are in vector space
- **Prompt augmentation:** injecting retrieved context into the LLM prompt before generation
- **RAG chain:** the full pipeline: query → retrieve → augment → generate
- **LangGraph:** state-machine / graph orchestration for agents (nodes, edges, conditional routing)
- **Agent state:** shared dictionary passed through the graph; each node reads and returns updates
- **LLM-as-a-judge:** a separate evaluator model scores another model’s outputs (faithfulness, relevancy)—analogous to a code review bot
- **DeepEval:** Python framework that calls an evaluator LLM to compute metrics on test cases
- **Faithfulness / answer relevancy:** RAG quality dimensions—grounding in context vs. topical relevance to the question
