"""Streamlit chat UI. Start the API first, then:  streamlit run ui.py"""

import os

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Helpdesk Agent", page_icon="🛠️")
st.title("Helpdesk Agent")

state = st.session_state
state.setdefault("history", [])
state.setdefault("thread_id", None)
state.setdefault("pending", [])


def call(path: str, payload: dict) -> None:
    try:
        r = httpx.post(API_URL + path, json=payload, headers={"X-User": user}, timeout=180)
        r.raise_for_status()
    except httpx.HTTPStatusError as e:
        st.error(e.response.json().get("detail", "Request failed"))
        return
    except httpx.HTTPError as e:
        st.error(f"Could not reach the API at {API_URL}: {e}")
        return
    data = r.json()
    state.thread_id, state.pending = data["thread_id"], data["pending"]
    if data["status"] == "done":
        state.history.append({"role": "assistant", **data})
    st.rerun()


def reset() -> None:
    state.history, state.thread_id, state.pending = [], None, []


with st.sidebar:
    user = st.text_input("Signed in as", "asha", on_change=reset) or "guest"
    st.button("New conversation", on_click=reset)
    st.caption("Try asking")
    st.markdown(
        "- How many days can I work from abroad?\n"
        "- Is the VPN down?\n"
        "- My laptop screen is cracked, open a ticket"
    )

for turn in state.history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["answer"])
        if turn.get("sources"):
            st.caption("Sources: " + " · ".join(turn["sources"]))
        if turn.get("trace"):
            with st.expander("How the agent got here"):
                st.write(" → ".join(turn["trace"]))

if state.pending:
    with st.chat_message("assistant"):
        st.warning("This needs your approval")
        for action in state.pending:
            st.write(f"**{action['tool']}**")
            st.json({k: v for k, v in action["args"].items() if k != "requester"})
        yes, no = st.columns(2)
        decision = None
        if yes.button("Approve", type="primary", width="stretch"):
            decision = True
        if no.button("Reject", width="stretch"):
            decision = False
        if decision is not None:
            with st.spinner("Working..."):
                call("/approve", {"thread_id": state.thread_id, "approved": decision})

if prompt := st.chat_input("Ask the helpdesk", disabled=bool(state.pending)):
    state.history.append({"role": "user", "answer": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.spinner("Thinking..."):
        call("/chat", {"message": prompt, "thread_id": state.thread_id})
