"""The agent, as a LangGraph state machine.

triage ─┬─ knowledge ─> retrieve ─> grade ─┬─ relevant ──> answer ─> verify ─> finalize
        │                   ^              ├─ nothing ───> rewrite      │
        │                   └──────────────┼──────────────────┘         │
        │                                  └─ out of tries ─> finalize  │
        │                              answer <── not grounded, retry ──┘
        └─ action ─────> act <──> tools
                          └─> approval (pauses for a human before any write)
"""

import asyncio
from typing import Annotated, Literal, TypedDict

from langchain.chat_models import init_chat_model
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, RetryPolicy, interrupt
from pydantic import BaseModel, Field, ValidationError

from app import prompts
from app.config import settings
from app.retrieval import Chunk, Retriever

# Read-only tools run freely. Anything not listed here needs human approval, so a tool added
# to the MCP server later is safe by default.
READ_ONLY_TOOLS = {"check_service_status", "list_my_tickets"}

NOT_FOUND = (
    "I couldn't find a reliable answer to that in the company documents. "
    "I can open a support ticket so a person can help. Would you like that?"
)


# ---------- state and structured outputs ----------


class State(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]  # the conversation, append-only
    # Everything below is scratch space that triage resets on each user message.
    route: Literal["knowledge", "action"]
    question: str
    query: str
    docs: list[Chunk]
    searches: int
    draft: str
    drafts: int
    problem: str
    tool_rounds: int


class Triage(BaseModel):
    route: Literal["knowledge", "action"]
    query: str = Field(description="Standalone search query")


class Grade(BaseModel):
    relevant: list[int] = Field(description="Numbers of the useful documents")


class Rewrite(BaseModel):
    query: str


class Verdict(BaseModel):
    grounded: bool
    problem: str = Field(description="Unsupported claims, or an empty string")


# ---------- helpers ----------


def build_llm():
    return init_chat_model(settings.llm_model, max_tokens=settings.llm_max_tokens)


def numbered(docs: list[Chunk]) -> str:
    return "\n\n".join(
        f'<document number="{i}" source="{d["id"]}">\n{d["text"]}\n</document>'
        for i, d in enumerate(docs, start=1)
    )


def transcript(messages: list[AnyMessage], last: int = 8) -> str:
    """Recent user and assistant text, without tool traffic."""
    turns = [
        f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {m.text}"
        for m in messages
        if isinstance(m, HumanMessage | AIMessage) and m.text
    ]
    return "\n".join(turns[-last:])


# ---------- graph ----------


def build_graph(llm, retriever: Retriever, tools: list, checkpointer):
    tools_by_name = {t.name: t for t in tools}
    llm_with_tools = llm.bind_tools(tools)

    async def ask(schema: type[BaseModel], system: str, user: str):
        """Call the LLM and get back a validated Pydantic object instead of free text."""
        model = llm.with_structured_output(schema, method="json_schema")
        result = await model.ainvoke([SystemMessage(system), HumanMessage(user)])
        if result is None:
            raise OutputParserException(f"Model returned no {schema.__name__}")
        return result

    async def triage(state: State):
        result = await ask(Triage, prompts.TRIAGE, transcript(state["messages"]))
        return {
            "route": result.route,
            "question": result.query,
            "query": result.query,
            "docs": [],
            "searches": 0,
            "draft": "",
            "drafts": 0,
            "problem": "",
            "tool_rounds": 0,
        }

    # --- knowledge path: corrective RAG ---

    async def retrieve(state: State):
        docs = await asyncio.to_thread(
            retriever.search, state["query"], settings.top_k, settings.retrieval_mode
        )
        return {"docs": docs, "searches": state["searches"] + 1}

    async def grade(state: State):
        docs = state["docs"]
        if not docs:
            return {}
        user = f"Question: {state['question']}\n\n{numbered(docs)}"
        result = await ask(Grade, prompts.GRADE, user)
        return {"docs": [d for i, d in enumerate(docs, start=1) if i in result.relevant]}

    def after_grade(state: State) -> Literal["answer", "rewrite", "finalize"]:
        if state["docs"]:
            return "answer"
        return "rewrite" if state["searches"] < settings.max_retrieval_attempts else "finalize"

    async def rewrite(state: State):
        user = f"Question: {state['question']}\nFailed query: {state['query']}"
        return {"query": (await ask(Rewrite, prompts.REWRITE, user)).query}

    async def answer(state: State):
        user = f"{numbered(state['docs'])}\n\nQuestion: {state['question']}"
        if state["problem"]:
            user += (
                f"\n\nA previous answer was rejected for unsupported claims: {state['problem']}\n"
                "Write a new answer without them."
            )
        reply = await llm.ainvoke([SystemMessage(prompts.ANSWER), HumanMessage(user)])
        return {"draft": reply.text, "drafts": state["drafts"] + 1, "problem": ""}

    async def verify(state: State):
        if not state["draft"]:  # e.g. the provider's safety filter declined
            return {"problem": "The answer was empty."}
        user = f"{numbered(state['docs'])}\n\nAnswer to check:\n{state['draft']}"
        result = await ask(Verdict, prompts.VERIFY, user)
        return {"problem": "" if result.grounded else result.problem or "Unsupported claims."}

    def after_verify(state: State) -> Literal["answer", "finalize"]:
        retry = state["problem"] and state["drafts"] < settings.max_answer_attempts
        return "answer" if retry else "finalize"

    async def finalize(state: State):
        """Only a verified answer reaches the user. Otherwise say so and offer a ticket."""
        if state["draft"] and not state["problem"]:
            return {"messages": [AIMessage(state["draft"])]}
        return {"docs": [], "messages": [AIMessage(NOT_FOUND)]}

    # --- action path: tool-calling agent with approval ---

    async def act(state: State):
        reply = await llm_with_tools.ainvoke([SystemMessage(prompts.ACT), *state["messages"]])
        return {"messages": [reply], "tool_rounds": state["tool_rounds"] + 1}

    def after_act(state: State) -> Literal["tools", "approval", "give_up", "__end__"]:
        calls = state["messages"][-1].tool_calls
        if not calls:
            return END
        if state["tool_rounds"] > settings.max_tool_rounds:
            return "give_up"
        return "tools" if all(c["name"] in READ_ONLY_TOOLS for c in calls) else "approval"

    def close_calls(state: State, reason: str) -> list[AnyMessage]:
        """Every tool call must get a result, or the next LLM request is invalid."""
        calls = state["messages"][-1].tool_calls
        return [ToolMessage(reason, tool_call_id=c["id"], status="error") for c in calls]

    async def approval(state: State) -> Command[Literal["tools", "act"]]:
        calls = [c for c in state["messages"][-1].tool_calls if c["name"] not in READ_ONLY_TOOLS]
        # interrupt() saves state and stops. The graph continues from here, possibly days later
        # or after a restart, when it is resumed with the human's decision.
        approved = interrupt([{"tool": c["name"], "args": c["args"]} for c in calls])
        if approved is True:
            return Command(goto="tools")
        rejected = close_calls(state, "Not run: the user rejected this action.")
        return Command(goto="act", update={"messages": rejected})

    async def run_tools(state: State, config: RunnableConfig):
        user = config["configurable"]["user"]

        async def run(call) -> ToolMessage:
            tool = tools_by_name.get(call["name"])
            if tool is None:
                return ToolMessage("Unknown tool.", tool_call_id=call["id"], status="error")
            args = dict(call["args"])
            if "requester" in tool.args:
                # Identity comes from the session, never from the model. Otherwise a prompt
                # injection could read or file tickets as somebody else.
                args["requester"] = user
            try:
                return await tool.ainvoke({**call, "args": args, "type": "tool_call"})
            except Exception as e:  # report it to the model, which can correct itself
                return ToolMessage(f"Error: {e}", tool_call_id=call["id"], status="error")

        calls = state["messages"][-1].tool_calls
        return {"messages": await asyncio.gather(*(run(c) for c in calls))}

    async def give_up(state: State):
        sorry = AIMessage("I wasn't able to finish that. Please try a more specific request.")
        return {"messages": [*close_calls(state, "Not run: step limit reached."), sorry]}

    # Network errors are retried by the LLM SDK. This covers malformed structured output.
    retry = RetryPolicy(max_attempts=2, retry_on=(OutputParserException, ValidationError))

    g = StateGraph(State)
    for node in (triage, grade, rewrite, verify):
        g.add_node(node.__name__, node, retry_policy=retry)
    for node in (retrieve, answer, finalize, act, approval, give_up):
        g.add_node(node.__name__, node)
    g.add_node("tools", run_tools)

    g.add_edge(START, "triage")
    g.add_conditional_edges(
        "triage", lambda s: s["route"], {"knowledge": "retrieve", "action": "act"}
    )
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", after_grade)
    g.add_edge("rewrite", "retrieve")
    g.add_edge("answer", "verify")
    g.add_conditional_edges("verify", after_verify)
    g.add_edge("finalize", END)
    g.add_conditional_edges("act", after_act)
    g.add_edge("tools", "act")
    g.add_edge("give_up", END)
    return g.compile(checkpointer=checkpointer)
