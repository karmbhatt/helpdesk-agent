"""MCP server exposing the ticket system. Any MCP client can use it, not only this app.

Run on its own with:  python -m app.mcp_server
"""

import json
import os
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from typing import Literal

from mcp.server.fastmcp import FastMCP

DB_PATH = os.environ.get("TICKETS_DB", "tickets.db")
# Stand-in for a real monitoring API.
SERVICES = {
    "vpn": "degraded: slow connections in the EU region, fix in progress",
    "email": "operational",
    "wifi": "operational",
    "payroll": "operational",
}

mcp = FastMCP("helpdesk", log_level="WARNING")


def connect() -> sqlite3.Connection:
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    db.execute(
        """CREATE TABLE IF NOT EXISTS tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT, requester TEXT NOT NULL, title TEXT NOT NULL,
            description TEXT NOT NULL, priority TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'open', created_at TEXT NOT NULL)"""
    )
    return db


@mcp.tool()
def check_service_status(service: Literal["vpn", "email", "wifi", "payroll"]) -> str:
    """Get the live status of a company IT service."""
    return f"{service}: {SERVICES[service]}"


@mcp.tool()
def list_my_tickets(requester: str) -> str:
    """List the current user's support tickets, newest first."""
    with closing(connect()) as db:
        rows = db.execute(
            "SELECT id, title, priority, status, created_at FROM tickets "
            "WHERE requester = ? ORDER BY id DESC LIMIT 20",
            (requester,),
        ).fetchall()
    return json.dumps([dict(r) for r in rows]) if rows else "No tickets found."


@mcp.tool()
def create_ticket(
    requester: str, title: str, description: str, priority: Literal["low", "medium", "high"]
) -> str:
    """Create a support ticket for the current user."""
    with closing(connect()) as db, db:
        cursor = db.execute(
            "INSERT INTO tickets (requester, title, description, priority, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (requester, title, description, priority, datetime.now(UTC).isoformat()),
        )
    return f"Created ticket #{cursor.lastrowid}"


if __name__ == "__main__":
    mcp.run()  # stdio transport
