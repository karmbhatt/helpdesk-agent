"""FastAPI service around the agent."""

import asyncio
import logging
import re
import sys
from collections import defaultdict
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal
from uuid import uuid4

import chromadb
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from langchain_core.messages import HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.config import ROOT, settings
from app.graph import build_graph, build_llm
from app.retrieval import Retriever, load_chunks

log = logging.getLogger(__name__)


@asynccontextmanager
async def open_graph(llm=None):
    """Connect everything the agent needs and clean it up afterwards."""
    settings.var_dir.mkdir(parents=True, exist_ok=True)
    retriever = await asyncio.to_thread(
        lambda: Retriever(
            load_chunks(settings.kb_dir),
            client=chromadb.PersistentClient(str(settings.var_dir / "chroma")),
        )
    )
    mcp_client = MultiServerMCPClient(
        {
            "helpdesk": {
                "transport": "stdio",
                "command": sys.executable,
                "args": ["-m", "app.mcp_server"],
                "cwd": str(ROOT),
                "env": {"TICKETS_DB": str(settings.var_dir / "tickets.db")},
            }
        }
    )
    async with (
        mcp_client.session("helpdesk") as session,
        AsyncSqliteSaver.from_conn_string(str(settings.var_dir / "conversations.db")) as saver,
    ):
        tools = await load_mcp_tools(session)
        yield build_graph(llm or build_llm(), retriever, tools, saver)


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with open_graph() as graph:
        app.state.graph = graph
        yield


app = FastAPI(title="Helpdesk Agent", lifespan=lifespan)
locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)  # one turn at a time per thread


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    thread_id: str | None = None


class ApprovalRequest(BaseModel):
    thread_id: str
    approved: bool


class ChatResponse(BaseModel):
    thread_id: str
    status: Literal["done", "needs_approval"]
    answer: str = ""
    sources: list[str] = []
    pending: list[dict[str, Any]] = []
    trace: list[str] = []  # the graph nodes that ran, in order


def current_user(x_user: Annotated[str, Header(min_length=1, max_length=100)]) -> str:
    """Demo identity. In production, replace this with your SSO / JWT validation."""
    return x_user


def get_graph(request: Request):
    return request.app.state.graph


User = Annotated[str, Depends(current_user)]
Graph = Annotated[Any, Depends(get_graph)]


def make_config(user: str, thread_id: str) -> dict:
    # The user is part of the storage key, so nobody can open another person's conversation.
    return {"configurable": {"thread_id": f"{user}:{thread_id}", "user": user}}


async def run(graph, graph_input, config: dict, thread_id: str) -> ChatResponse:
    trace: list[str] = []
    try:
        async for update in graph.astream(graph_input, config, stream_mode="updates"):
            trace += [name for name in update if not name.startswith("__")]
    except Exception as e:
        log.exception("Agent run failed")
        raise HTTPException(502, "The assistant hit an error. Please try again.") from e

    state = await graph.aget_state(config)
    if state.interrupts:
        pending = state.interrupts[0].value
        return ChatResponse(
            thread_id=thread_id, status="needs_approval", pending=pending, trace=trace
        )
    answer = state.values["messages"][-1].text or "I can't help with that request."
    docs = state.values.get("docs", [])
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)})
    sources = [f"[{n}] {docs[n - 1]['id']}" for n in cited if 1 <= n <= len(docs)]
    return ChatResponse(
        thread_id=thread_id, status="done", answer=answer, sources=sources, trace=trace
    )


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/chat")
async def chat(body: ChatRequest, user: User, graph: Graph) -> ChatResponse:
    thread_id = body.thread_id or uuid4().hex
    config = make_config(user, thread_id)
    async with locks[config["configurable"]["thread_id"]]:
        if (await graph.aget_state(config)).interrupts:
            raise HTTPException(409, "Approve or reject the pending action first.")
        graph_input = {"messages": [HumanMessage(body.message)]}
        return await run(graph, graph_input, config, thread_id)


@app.post("/approve")
async def approve(body: ApprovalRequest, user: User, graph: Graph) -> ChatResponse:
    config = make_config(user, body.thread_id)
    async with locks[config["configurable"]["thread_id"]]:
        if not (await graph.aget_state(config)).interrupts:
            raise HTTPException(409, "There is no action waiting for approval.")
        return await run(graph, Command(resume=body.approved), config, body.thread_id)
