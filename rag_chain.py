"""
Phase 4.2 - RAG Chain: Bridge Local Vector DB to Cloud LLM
===========================================================
This script connects our local ChromaDB (company policies) to our
fine-tuned Llama 3.1 8B running on Google Colab via ngrok.

Data flow:
  User input → ChromaDB query → Augmented prompt → HTTP POST → JSON response

This runs locally on CPU. Only the LLM inference happens on the cloud GPU.
"""

import json
import requests
import chromadb
from chromadb.utils import embedding_functions
from pathlib import Path

# ---------------------------------------------------------------------------
# SECTION 1: Configuration
# ---------------------------------------------------------------------------
# NGROK_URL: Paste your ngrok URL from the Colab notebook here.
# This changes every time you restart the Colab server.
# The /extract endpoint is where our FastAPI server listens.
# ---------------------------------------------------------------------------

NGROK_URL = "https://your-ngrok-url.ngrok-free.app"

CHROMA_DB_PATH = str(Path(__file__).parent / "chroma_db")
COLLECTION_NAME = "company_policies"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# How many seconds to wait for the Colab server to respond.
# LLM inference on T4 takes 2-10 seconds. We give it 30 to be safe.
REQUEST_TIMEOUT = 30

# ---------------------------------------------------------------------------
# SECTION 2: Connect to the Existing ChromaDB
# ---------------------------------------------------------------------------
# We DON'T create a new database here. We open the one that
# setup_vectordb.py already built and populated with policy documents.
# This is like opening an existing SQLite file: the data is already there.
# ---------------------------------------------------------------------------

def connect_to_vectordb():
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL,
    )

    collection = client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
    )

    print(f"Connected to ChromaDB ({collection.count()} documents)")
    return collection


# ---------------------------------------------------------------------------
# SECTION 3: Retrieve Relevant Context
# ---------------------------------------------------------------------------
# Given a user's question, find the most relevant policy document.
# Returns the document text, its ID, and the similarity score.
#
# Under the hood:
#   1. The user's question is embedded into a 384-dim vector
#   2. ChromaDB finds the nearest stored vector (cosine similarity)
#   3. The original document text is returned
# ---------------------------------------------------------------------------

def retrieve_context(collection, user_query: str) -> dict:
    results = collection.query(
        query_texts=[user_query],
        n_results=1,
    )

    document = results["documents"][0][0]
    doc_id = results["ids"][0][0]
    distance = results["distances"][0][0]
    similarity = 1 - distance
    metadata = results["metadatas"][0][0]

    return {
        "document": document,
        "doc_id": doc_id,
        "similarity": similarity,
        "category": metadata.get("category", "Unknown"),
    }


# ---------------------------------------------------------------------------
# SECTION 4: Build the Augmented Prompt
# ---------------------------------------------------------------------------
# This is the core of RAG: combining retrieved context with the user's
# question into a single string that the LLM can understand.
#
# The template is like an f-string or Jinja2 template:
#   - {context} = the policy document from ChromaDB
#   - {question} = what the user typed
#
# We format it to look like the kind of text our model was trained on,
# so it knows to extract structured JSON from it.
# ---------------------------------------------------------------------------

AUGMENTED_TEMPLATE = """The following is a company policy document followed by an employee request. Extract all relevant information from both the policy and the request into structured JSON.

COMPANY POLICY:
{context}

EMPLOYEE REQUEST:
{question}"""


def build_augmented_prompt(context: str, user_question: str) -> str:
    return AUGMENTED_TEMPLATE.format(
        context=context,
        question=user_question,
    )


# ---------------------------------------------------------------------------
# SECTION 5: Call the Colab LLM API
# ---------------------------------------------------------------------------
# This sends an HTTP POST request to our FastAPI server on Colab.
#
# The request structure (what we send):
#   POST https://<ngrok-url>/extract
#   Headers: {"Content-Type": "application/json"}
#   Body:    {"text": "<the augmented prompt string>"}
#
# The response structure (what we get back):
#   {
#     "success": true,
#     "data": { ...extracted JSON fields... },
#     "raw": "...raw model output string..."
#   }
#
# Error handling covers three failure modes:
#   1. ConnectionError: Colab is not running or ngrok expired
#   2. Timeout: Model is taking too long (GPU overloaded)
#   3. HTTP errors: Server returned 4xx/5xx status code
#
# In production, you'd also add:
#   - Retry logic (try 3 times with exponential backoff)
#   - Circuit breaker (stop trying after N consecutive failures)
#   - Logging (record every request/response for debugging)
#   - Authentication (API key in the header)
# ---------------------------------------------------------------------------

def _post_json(path: str, text: str) -> dict:
    """POST {"text": ...} to NGROK_URL + path; shared error handling."""
    url = f"{NGROK_URL}{path}"
    try:
        response = requests.post(
            url,
            json={"text": text},
            headers={"Content-Type": "application/json"},
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        return {
            "success": False,
            "error": "CONNECTION_FAILED",
            "message": (
                "Could not connect to the Colab server. "
                "Make sure the Colab notebook is running and the ngrok URL is correct. "
                f"Tried: {url}"
            ),
        }

    except requests.exceptions.Timeout:
        return {
            "success": False,
            "error": "TIMEOUT",
            "message": (
                f"The server did not respond within {REQUEST_TIMEOUT} seconds. "
                "The GPU might be overloaded or Colab may have disconnected."
            ),
        }

    except requests.exceptions.HTTPError as e:
        return {
            "success": False,
            "error": "HTTP_ERROR",
            "message": f"Server returned error: {e.response.status_code} {e.response.reason}",
        }

    except requests.exceptions.RequestException as e:
        return {
            "success": False,
            "error": "UNKNOWN",
            "message": f"Unexpected error: {str(e)}",
        }


def call_llm_api(augmented_prompt: str) -> dict:
    """POST /extract -- structured extraction from augmented RAG prompt."""
    return _post_json("/extract", augmented_prompt)


def call_route_api(user_message: str) -> dict:
    """
    POST /route -- LLM classifies the user message as RAG or ACTION.

    On success, data looks like: {"route": "RAG"} or {"route": "ACTION"}.
    Requires the Colab notebook to expose /route (see notebooks/inference_api_notebook.ipynb).
    """
    return _post_json("/route", user_message)


def call_action_args_api(user_message: str) -> dict:
    """
    POST /action_args -- LLM extracts tool arguments from natural language.

    On success, data looks like: {"order_id": 1002} or {"order_id": null}.
    Requires the Colab notebook to expose /action_args (see notebooks/inference_api_notebook.ipynb).
    """
    return _post_json("/action_args", user_message)


# ---------------------------------------------------------------------------
# SECTION 6: Display Results
# ---------------------------------------------------------------------------

def display_results(user_query, context_info, augmented_prompt, llm_response):
    print(f"\n{'=' * 60}")
    print("RAG CHAIN RESULT")
    print(f"{'=' * 60}")

    print(f"\n  [1] YOUR QUESTION:")
    print(f"      {user_query}")

    print(f"\n  [2] RETRIEVED POLICY:")
    print(f"      ID:         {context_info['doc_id']}")
    print(f"      Category:   {context_info['category']}")
    print(f"      Similarity: {context_info['similarity']:.1%}")
    print(f"      Text:       {context_info['document'][:100]}...")

    print(f"\n  [3] AUGMENTED PROMPT (sent to LLM):")
    print(f"      {augmented_prompt[:150]}...")
    print(f"      (total length: {len(augmented_prompt)} characters)")

    print(f"\n  [4] LLM RESPONSE:")
    if llm_response.get("success"):
        data = llm_response["data"]
        print(f"      Status: SUCCESS")
        print(f"      Extracted fields:")
        for key, value in data.items():
            print(f"        {key}: {value}")
    else:
        print(f"      Status: FAILED")
        error = llm_response.get("error", "Unknown")
        message = llm_response.get("message", "No details available")
        print(f"      Error:   {error}")
        print(f"      Details: {message}")

    print(f"\n{'=' * 60}")


# ---------------------------------------------------------------------------
# SECTION 7: Main Interactive Loop
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("RAG CHAIN -- Local DB → Cloud LLM")
    print("=" * 60)
    print(f"  ngrok endpoint: {NGROK_URL}/extract")
    print(f"  Vector DB:      {CHROMA_DB_PATH}")
    print(f"  Type 'quit' to exit.\n")

    if NGROK_URL == "https://your-ngrok-url.ngrok-free.app":
        print("  WARNING: You haven't set your ngrok URL!")
        print("  Edit NGROK_URL at the top of this file.\n")

    collection = connect_to_vectordb()

    while True:
        user_query = input("\nYour question: ").strip()

        if not user_query:
            continue
        if user_query.lower() in ("quit", "exit", "q"):
            print("Goodbye.")
            break

        # Step 1: Retrieve relevant context from ChromaDB
        print("\n  Searching vector database...")
        context_info = retrieve_context(collection, user_query)
        print(f"  Found: {context_info['doc_id']} ({context_info['similarity']:.1%} match)")

        # Step 2: Build the augmented prompt
        augmented_prompt = build_augmented_prompt(
            context=context_info["document"],
            question=user_query,
        )

        # Step 3: Send to the LLM API
        print(f"  Sending to LLM at {NGROK_URL}...")
        llm_response = call_llm_api(augmented_prompt)

        # Step 4: Display everything
        display_results(user_query, context_info, augmented_prompt, llm_response)


if __name__ == "__main__":
    main()
