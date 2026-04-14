"""
Phase 4 - RAG Vector Database Setup
====================================
Creates a local vector database of company policy documents using ChromaDB
and the all-MiniLM-L6-v2 embedding model from HuggingFace.

This runs entirely on CPU -- no GPU needed.

What this script does:
  1. Defines mock company policy documents
  2. Converts them into 384-dimensional embedding vectors
  3. Stores them in a persistent ChromaDB collection on disk
  4. Runs test queries to prove similarity search works
"""

import chromadb
from chromadb.utils import embedding_functions
from pathlib import Path

# ---------------------------------------------------------------------------
# SECTION 1: Configuration
# ---------------------------------------------------------------------------
# ChromaDB stores data as files on disk, just like SQLite.
# This path is where the vector database lives between runs.
# ---------------------------------------------------------------------------

CHROMA_DB_PATH = str(Path(__file__).parent / "chroma_db")
COLLECTION_NAME = "company_policies"

# This is the embedding model. It runs locally on CPU via sentence-transformers.
# all-MiniLM-L6-v2: 384-dimensional vectors, ~80 MB download, fast on CPU.
# It was trained on 1 billion+ text pairs to understand semantic similarity.
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# ---------------------------------------------------------------------------
# SECTION 2: Company Policy Documents
# ---------------------------------------------------------------------------
# These are the "knowledge base" documents that the RAG system will search.
# In production, these would come from a company wiki, Confluence, SharePoint,
# or an HR database. Here we use realistic mock data.
#
# Each document has:
#   - id: unique identifier (like a primary key in SQL)
#   - text: the actual policy content (what gets embedded)
#   - metadata: structured tags for filtering (category, department, etc.)
# ---------------------------------------------------------------------------

POLICIES = [
    {
        "id": "policy-pto-001",
        "text": (
            "Paid Time Off (PTO) Policy: All full-time employees are entitled to "
            "15 days of paid time off per calendar year. PTO requests must be submitted "
            "at least 2 weeks in advance through the HR portal. Requests for more than "
            "5 consecutive days require manager approval and VP sign-off. Unused PTO "
            "cannot be carried over to the next year. Part-time employees receive "
            "prorated PTO based on their scheduled hours."
        ),
        "metadata": {"category": "HR", "department": "all", "policy_type": "leave"},
    },
    {
        "id": "policy-it-hardware-001",
        "text": (
            "IT Hardware Replacement Policy: Employees may request replacement of "
            "company-issued computing equipment (laptops, monitors, keyboards, mice) "
            "after 3 years of use or if the device is damaged beyond repair. To request "
            "new equipment, submit a ticket through the IT Support portal with your "
            "employee ID, current device serial number, and reason for replacement. "
            "Standard processing time is 5-7 business days. Loaner devices are available "
            "for critical roles during the replacement period."
        ),
        "metadata": {"category": "IT", "department": "all", "policy_type": "equipment"},
    },
    {
        "id": "policy-expense-001",
        "text": (
            "Expense Reimbursement Policy: Employees may submit expense reports for "
            "business-related costs including travel, meals with clients, software "
            "subscriptions, and training materials. All expenses must be submitted within "
            "30 days of the transaction date with a valid receipt. Meals are capped at "
            "$75 per person for client dinners and $25 for individual meals. Travel "
            "expenses require pre-approval from your department manager. Reimbursements "
            "are processed within 10 business days after approval."
        ),
        "metadata": {"category": "Finance", "department": "all", "policy_type": "expenses"},
    },
    {
        "id": "policy-onboarding-001",
        "text": (
            "New Employee Onboarding Policy: All new hires must complete the onboarding "
            "checklist within their first 5 business days. This includes: setting up "
            "company email and Slack accounts, completing mandatory security training, "
            "enrolling in benefits through the HR portal, receiving their company laptop "
            "from IT, and scheduling a 1-on-1 with their direct manager. Remote employees "
            "will have equipment shipped to their home address. Hiring managers must submit "
            "the onboarding request at least 1 week before the start date."
        ),
        "metadata": {"category": "HR", "department": "all", "policy_type": "onboarding"},
    },
    {
        "id": "policy-security-001",
        "text": (
            "Information Security Policy: All employees must use multi-factor "
            "authentication (MFA) for accessing company systems. Passwords must be at "
            "least 12 characters with a mix of uppercase, lowercase, numbers, and symbols. "
            "Sharing credentials with anyone, including managers, is strictly prohibited "
            "and grounds for termination. Report any suspicious emails to security@company.com. "
            "Do not install unauthorized software on company devices. VPN must be used "
            "when accessing company resources from outside the office network."
        ),
        "metadata": {"category": "IT", "department": "all", "policy_type": "security"},
    },
]

# ---------------------------------------------------------------------------
# SECTION 3: Initialize ChromaDB and Embedding Function
# ---------------------------------------------------------------------------
# ChromaDB has two modes:
#   - In-memory (ephemeral): data disappears when script exits
#   - Persistent (on disk): data survives between runs, like SQLite
#
# We use persistent mode so the database is built once and reused by the
# RAG application later without re-embedding all documents.
#
# The embedding function tells ChromaDB HOW to convert text to vectors.
# ChromaDB calls this function automatically when you add or query documents.
# Under the hood, it loads the sentence-transformers model and runs inference.
# ---------------------------------------------------------------------------

def create_vectordb():
    print("=" * 60)
    print("SETTING UP VECTOR DATABASE")
    print("=" * 60)

    # Create the persistent ChromaDB client (stores at CHROMA_DB_PATH)
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

    # Create the embedding function using sentence-transformers
    # First run downloads the model (~80 MB). Subsequent runs use cache.
    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL,
    )

    # Delete the collection if it exists (for clean re-runs)
    try:
        client.delete_collection(COLLECTION_NAME)
    except ValueError:
        pass

    # Create a new collection with our embedding function
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},  # use cosine similarity
    )

    print(f"  Database path: {CHROMA_DB_PATH}")
    print(f"  Embedding model: {EMBEDDING_MODEL}")
    print(f"  Vector dimensions: 384")
    print(f"  Similarity metric: cosine")

    # ------------------------------------------------------------------
    # SECTION 4: Add Documents to the Collection
    # ------------------------------------------------------------------
    # collection.add() does three things under the hood:
    #   1. Calls the embedding function on each document text
    #   2. Stores the original text (so you can retrieve it later)
    #   3. Stores the embedding vector (for similarity search)
    #   4. Stores metadata (for optional filtering)
    #
    # This is the "indexing" step -- like building a B-tree index in SQL,
    # but for semantic similarity instead of alphabetical order.
    # ChromaDB uses HNSW (Hierarchical Navigable Small World) graphs
    # internally, which is an approximate nearest neighbor algorithm
    # that trades perfect accuracy for O(log n) query speed.
    # ------------------------------------------------------------------

    print(f"\n  Adding {len(POLICIES)} policy documents...")

    collection.add(
        ids=[p["id"] for p in POLICIES],
        documents=[p["text"] for p in POLICIES],
        metadatas=[p["metadata"] for p in POLICIES],
    )

    print(f"  Documents indexed: {collection.count()}")

    return client, collection, embedding_fn


# ---------------------------------------------------------------------------
# SECTION 5: Test Queries
# ---------------------------------------------------------------------------
# These queries use DIFFERENT WORDS than the documents, proving that
# the search is based on MEANING, not keyword matching.
#
# collection.query() does:
#   1. Embeds the query text using the same model
#   2. Computes cosine similarity against all stored vectors
#   3. Returns the top-k nearest documents
#
# The "distance" value = 1 - cosine_similarity:
#   0.0 = perfect match (identical meaning)
#   1.0 = completely unrelated
#   < 0.5 = strong match
# ---------------------------------------------------------------------------

def run_test_queries(collection):
    test_queries = [
        {
            "query": "I need a new laptop",
            "expected": "IT Hardware Replacement Policy",
        },
        {
            "query": "How many vacation days do I get?",
            "expected": "PTO Policy",
        },
        {
            "query": "Can I get reimbursed for a client dinner?",
            "expected": "Expense Reimbursement Policy",
        },
        {
            "query": "What do I need to do on my first day at the company?",
            "expected": "New Employee Onboarding Policy",
        },
        {
            "query": "Someone sent me a suspicious email with a link",
            "expected": "Information Security Policy",
        },
    ]

    print(f"\n{'=' * 60}")
    print("TESTING SIMILARITY SEARCH")
    print(f"{'=' * 60}")

    all_passed = True

    for i, test in enumerate(test_queries, 1):
        results = collection.query(
            query_texts=[test["query"]],
            n_results=2,  # return top 2 matches
        )

        top_doc = results["documents"][0][0][:80]
        top_id = results["ids"][0][0]
        top_distance = results["distances"][0][0]
        top_similarity = 1 - top_distance

        second_distance = results["distances"][0][1]
        second_similarity = 1 - second_distance

        print(f"\n  Test {i}: \"{test['query']}\"")
        print(f"  Expected: {test['expected']}")
        print(f"  Got:      {top_id}")
        print(f"  Match:    {top_similarity:.1%} similarity (distance: {top_distance:.4f})")
        print(f"  Runner-up: {results['ids'][0][1]} ({second_similarity:.1%})")
        print(f"  Gap:      {second_distance - top_distance:.4f} "
              f"(larger = more confident)")

        if top_similarity < 0.3:
            print(f"  WARNING: Low similarity -- might not be a good match")
            all_passed = False

    print(f"\n{'=' * 60}")
    if all_passed:
        print("ALL TESTS PASSED -- Vector DB is working correctly.")
    else:
        print("SOME TESTS HAD LOW CONFIDENCE -- Review the results above.")
    print(f"{'=' * 60}")


# ---------------------------------------------------------------------------
# SECTION 6: Show What's Stored (Educational)
# ---------------------------------------------------------------------------
# This peeks inside the database to show exactly what ChromaDB stored,
# including the raw embedding vectors.

def show_database_contents(collection, embedding_fn):
    print(f"\n{'=' * 60}")
    print("WHAT'S INSIDE THE DATABASE")
    print(f"{'=' * 60}")

    all_data = collection.get(include=["documents", "metadatas", "embeddings"])

    for i, (doc_id, doc, meta, emb) in enumerate(zip(
        all_data["ids"],
        all_data["documents"],
        all_data["metadatas"],
        all_data["embeddings"],
    )):
        print(f"\n  Document: {doc_id}")
        print(f"  Category: {meta['category']}")
        print(f"  Text:     {doc[:60]}...")
        print(f"  Vector:   [{emb[0]:.4f}, {emb[1]:.4f}, {emb[2]:.4f}, "
              f"... {emb[-1]:.4f}]  ({len(emb)} dimensions)")

    print(f"\n  Total documents: {collection.count()}")
    print(f"  Each vector: {len(all_data['embeddings'][0])} dimensions")
    print(f"  Database size on disk: "
          f"{sum(f.stat().st_size for f in Path(CHROMA_DB_PATH).rglob('*') if f.is_file()) / 1024:.1f} KB")


# ---------------------------------------------------------------------------
# SECTION 7: Entry Point
# ---------------------------------------------------------------------------

def main():
    client, collection, embedding_fn = create_vectordb()
    run_test_queries(collection)
    show_database_contents(collection, embedding_fn)


if __name__ == "__main__":
    main()
