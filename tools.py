"""
Phase 6 -- Tools: SQLite order lookup
=====================================
`check_order_status` is the concrete function we later "expose" to the LLM
via JSON argument parsing (tool calling). The LLM does not run SQL; Python does.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent / "orders.db"


def init_orders_database() -> None:
    """
    Create orders.db and seed mock rows. Safe to call repeatedly (INSERT OR REPLACE).
    """
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS orders (
                order_id INTEGER PRIMARY KEY,
                customer_name TEXT NOT NULL,
                status TEXT NOT NULL,
                amount REAL NOT NULL
            )
            """
        )
        samples = [
            (1001, "Alice Johnson", "Shipped", 249.99),
            (1002, "Bob Smith", "Processing", 89.50),
            (1003, "Carol Davis", "Delivered", 1200.00),
            (1004, "Diego Martinez", "Cancelled", 45.00),
        ]
        conn.executemany(
            """
            INSERT OR REPLACE INTO orders (order_id, customer_name, status, amount)
            VALUES (?, ?, ?, ?)
            """,
            samples,
        )
        conn.commit()
    finally:
        conn.close()


def check_order_status(order_id: int) -> str:
    """
    Look up one order by primary key. Returns a human-readable line for the agent state.

    This is the "tool": pure Python + SQLite. No GPU, deterministic.
    """
    conn = sqlite3.connect(DB_PATH)
    try:
        row = conn.execute(
            "SELECT customer_name, status, amount FROM orders WHERE order_id = ?",
            (order_id,),
        ).fetchone()
        if row is None:
            return f"No order found for order_id={order_id}."
        name, status, amount = row
        return (
            f"Order {order_id}: customer={name!r}, status={status!r}, amount=${amount:.2f}"
        )
    finally:
        conn.close()


if __name__ == "__main__":
    init_orders_database()
    print(f"Seeded {DB_PATH}")
    for oid in (1001, 1002, 9999):
        print(check_order_status(oid))
