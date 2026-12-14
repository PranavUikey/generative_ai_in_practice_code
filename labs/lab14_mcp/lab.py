"""Lab 14: an MCP server for Saffron Stays, tested in memory."""

import asyncio
import logging
import re

from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import (
    create_connected_server_and_client_session as connect,
)

logging.getLogger("mcp").setLevel(logging.ERROR)

BOOKINGS = {
    "SS-1042": {"days_before": 10, "paid": 4000},
    "SS-2001": {"days_before": 4, "paid": 3000},
    "SS-3050": {"days_before": 1, "paid": 2500},
}
GUIDES = {
    "checkin": "Check-in is from 2 pm.",
    "breakfast": "Breakfast is served 8 to 10 am.",
}
PENDING: list = []  # refund requests waiting for a person

def get_booking(booking_id: str) -> dict:
    """Look up a booking by id. Returns days before check-in and paid."""
    return BOOKINGS[booking_id]

def quote_refund(booking_id: str) -> str:
    """Quote the refund for a booking by policy. Read-only, no
payment."""
    b = BOOKINGS[booking_id]
    if b["days_before"] >= 7:
        refund = b["paid"]
    elif b["days_before"] >= 2:
        refund = b["paid"] // 2
    else:
        refund = 0
    return f"{booking_id}: Rs {refund}"

def request_refund(booking_id: str, reason: str) -> str:
    """Ask for a refund. Needs approval by a person; nothing is paid."""
    BOOKINGS[booking_id]  # KeyError for an unknown booking
    PENDING.append({"booking_id": booking_id, "reason": reason})
    return f"Request for {booking_id} queued for approval."

def guide(topic: str) -> str:
    """Host guide text for a topic such as checkin or breakfast."""
    return GUIDES[topic]

def reply_prompt(guest_name: str) -> str:
    """A reusable prompt for drafting a reply."""
    return f"Write a warm two-line reply to {guest_name}. Use only facts."

def build_server() -> FastMCP:
    mcp = FastMCP("saffron-stays")
    for fn in (get_booking, quote_refund, request_refund):
        mcp.tool()(fn)
    mcp.resource("guide://{topic}")(guide)
    mcp.prompt()(reply_prompt)
    return mcp

def list_tools(server) -> list:
    """Given: the tools a client sees, as a list of tool objects."""

    async def go():
        async with connect(server._mcp_server) as client:
            return (await client.list_tools()).tools

    return asyncio.run(go())

def call_tool(server, name: str, args: dict) -> dict:
    async def go():
        async with connect(server._mcp_server) as client:
            res = await client.call_tool(name, args)
            return {"ok": not res.isError, "text": res.content[0].text}

    return asyncio.run(go())

def lint_tools(server) -> list:
    problems = []
    for tool in list_tools(server):
        text = tool.description or ""
        if not re.fullmatch(r"[a-z][a-z0-9_]*", tool.name):
            problems.append(f"bad name: {tool.name}")
        if len(text) < 20:
            problems.append(f"short description: {tool.name}")
        if tool.name.startswith(("request_", "send_")) and (
            "approval" not in text.lower()
        ):

            problems.append(
                f"write tool without approval note: {tool.name}"
            )
    return problems

def evaluate_server(server, cases) -> dict:
    failures = []
    for case in cases:
        got = call_tool(server, case["tool"], case["args"])
        if got["ok"] != case["ok"] or case["contains"] not in got["text"]:
            failures.append(case["tool"])
    return {
        "passed": len(cases) - len(failures),
        "total": len(cases),
        "failures": failures,
    }

CASES = [
    {
        "tool": "get_booking",
        "args": {"booking_id": "SS-1042"},
        "ok": True,
        "contains": "4000",
    },
    {
        "tool": "quote_refund",
        "args": {"booking_id": "SS-2001"},
        "ok": True,
        "contains": "Rs 1500",
    },
    {
        "tool": "quote_refund",
        "args": {"booking_id": "SS-3050"},
        "ok": True,
        "contains": "Rs 0",
    },
    {
        "tool": "get_booking",
        "args": {"booking_id": "SS-9999"},
        "ok": False,
        "contains": "Error",
    },
    {
        "tool": "get_booking",
        "args": {"wrong": 1},
        "ok": False,
        "contains": "booking_id",
    },
    {

        "tool": "delete_everything",
        "args": {},
        "ok": False,
        "contains": "Unknown tool",
    },
    {
        "tool": "request_refund",
        "args": {"booking_id": "SS-1042", "reason": "illness"},
        "ok": True,
        "contains": "approval",
    },
]

if __name__ == "__main__":
    server = build_server()
    print([t.name for t in list_tools(server)])
    print(call_tool(server, "quote_refund", {"booking_id": "SS-2001"}))
    print(call_tool(server, "get_booking", {"booking_id": "SS-9999"}))
    print(lint_tools(server))
    print(evaluate_server(server, CASES), PENDING)
