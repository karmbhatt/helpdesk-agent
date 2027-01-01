"""End-to-end tests: real graph, API, MCP server and databases. Only the LLM is scripted."""

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app import api
from app.config import settings
from app.graph import NOT_FOUND, Grade, Rewrite, Triage, Verdict


class ScriptedLLM:
    """Returns prepared replies in order, and records what it was sent."""

    def __init__(self):
        self.script, self.calls = [], []

    def _next(self, messages, expected_type):
        self.calls.append(messages)
        reply = self.script.pop(0)
        assert isinstance(reply, expected_type), f"expected {expected_type}, script has {reply!r}"
        return reply

    def with_structured_output(self, schema, method=None):
        return RunnableLambda(lambda m: self._next(m, schema))

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        return self._next(messages, AIMessage)


def tool_call(name, **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"call_{name}"}])


TICKET = dict(requester="boss", title="Cracked screen", description="Broken", priority="medium")


@pytest.fixture
def llm():
    return ScriptedLLM()


@pytest.fixture
def post(llm, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "var_dir", tmp_path)

    async def scenario(*steps):
        """Run requests against one live app. Each step is (path, body[, user])."""
        results = []
        async with api.open_graph(llm) as graph:
            api.app.state.graph = graph
            transport = httpx.ASGITransport(api.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                for path, body, *user in steps:
                    headers = {"X-User": user[0] if user else "asha"}
                    results.append(await client.post(path, json=body, headers=headers))
        return results

    return scenario


async def test_answers_with_sources(llm, post):
    llm.script = [
        Triage(route="knowledge", query="error 809 vpn"),
        Grade(relevant=[1]),
        AIMessage("A firewall is blocking the tunnel [1]."),
        Verdict(grounded=True, problem=""),
    ]
    [r] = await post(("/chat", {"message": "I get error 809"}))
    body = r.json()
    assert body["sources"] == ["[1] vpn.md#Troubleshooting"]
    assert body["trace"] == ["triage", "retrieve", "grade", "answer", "verify", "finalize"]


async def test_rewrites_query_then_admits_it_does_not_know(llm, post):
    llm.script = [
        Triage(route="knowledge", query="pet policy"),
        Grade(relevant=[]),
        Rewrite(query="animals in the office"),
        Grade(relevant=[]),
    ]
    [r] = await post(("/chat", {"message": "Can I bring my dog?"}))
    assert r.json()["answer"] == NOT_FOUND
    assert r.json()["trace"].count("retrieve") == 2


async def test_ungrounded_answer_is_never_shown(llm, post):
    llm.script = [
        Triage(route="knowledge", query="vacation days"),
        Grade(relevant=[1]),
        AIMessage("You get 99 days [1]."),
        Verdict(grounded=False, problem="99 days"),
        AIMessage("You get 98 days [1]."),
        Verdict(grounded=False, problem="98 days"),
    ]
    [r] = await post(("/chat", {"message": "How much vacation?"}))
    assert r.json()["answer"] == NOT_FOUND
    assert "99 days" in llm.calls[4][-1].content  # the retry was told what was wrong


async def test_ticket_waits_for_approval_and_uses_session_identity(llm, post):
    llm.script = [
        Triage(route="action", query="open ticket"),
        tool_call("create_ticket", **TICKET),
        AIMessage("Ticket #1 is open."),
        Triage(route="action", query="my tickets"),
        tool_call("list_my_tickets", requester=""),
        AIMessage("You have one ticket."),
    ]
    pending, blocked, done, again, listed = await post(
        ("/chat", {"message": "Screen cracked, open a ticket", "thread_id": "t"}),
        ("/chat", {"message": "hello?", "thread_id": "t"}),
        ("/approve", {"thread_id": "t", "approved": True}),
        ("/approve", {"thread_id": "t", "approved": True}),
        ("/chat", {"message": "Show my tickets", "thread_id": "t"}),
    )
    assert pending.json()["status"] == "needs_approval"
    assert pending.json()["pending"][0]["tool"] == "create_ticket"
    assert blocked.status_code == 409
    assert done.json()["answer"] == "Ticket #1 is open."
    assert again.status_code == 409  # a double click cannot create two tickets
    assert listed.status_code == 200
    # The model asked for requester="boss", but the ticket belongs to the signed-in user.
    assert "Cracked screen" in llm.calls[-1][-1].text


async def test_rejected_ticket_is_not_created(llm, post):
    llm.script = [
        Triage(route="action", query="open ticket"),
        tool_call("create_ticket", **TICKET),
        AIMessage("Okay, I did not open it."),
        Triage(route="action", query="my tickets"),
        tool_call("list_my_tickets", requester=""),
        AIMessage("None."),
    ]
    await post(
        ("/chat", {"message": "Open a ticket", "thread_id": "t"}),
        ("/approve", {"thread_id": "t", "approved": False}),
        ("/chat", {"message": "Show my tickets", "thread_id": "t"}),
    )
    assert "rejected" in llm.calls[2][-1].text
    assert "No tickets found" in llm.calls[-1][-1].text


async def test_pending_approval_survives_restart_and_is_private(llm, post):
    llm.script = [
        Triage(route="action", query="open ticket"),
        tool_call("create_ticket", **TICKET),
        AIMessage("Done."),
    ]
    await post(("/chat", {"message": "Open a ticket", "thread_id": "t"}))
    # A second app instance on the same data directory simulates a restart.
    other_user, owner = await post(
        ("/approve", {"thread_id": "t", "approved": True}, "mallory"),
        ("/approve", {"thread_id": "t", "approved": True}),
    )
    assert other_user.status_code == 409
    assert owner.json()["answer"] == "Done."


async def test_tool_loop_is_bounded(llm, post):
    llm.script = [Triage(route="action", query="status")]
    llm.script += [tool_call("check_service_status", service="vpn") for _ in range(6)]
    [r] = await post(("/chat", {"message": "Is the VPN up?"}))
    assert r.json()["trace"][-1] == "give_up"
    assert r.json()["trace"].count("tools") == settings.max_tool_rounds
