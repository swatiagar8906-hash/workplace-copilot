"""Streamlit chat UI for Workplace Copilot.

This is a separate program from the API. It talks to the FastAPI server only
over HTTP: POST /login to get a token, GET /me to see who is logged in, and
POST /ask with the token for every question. The UI never decides the role;
the server reads it from the token.

Run (with the API already running in another terminal):
    streamlit run ui/app.py
"""

import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
TIMEOUT = 60   # seconds; an answer needs a retrieval plus an LLM call

st.set_page_config(page_title="Workplace Copilot")


# ---------- talking to the API ----------

def auth_header(token):
    return {"Authorization": f"Bearer {token}"}


def api_login(username, password):
    return requests.post(
        f"{API_URL}/login",
        json={"username": username, "password": password},
        timeout=TIMEOUT,
    )


def api_me(token):
    return requests.get(f"{API_URL}/me", headers=auth_header(token), timeout=TIMEOUT)


def api_ask(question, token):
    return requests.post(
        f"{API_URL}/ask",
        json={"question": question},
        headers=auth_header(token),
        timeout=TIMEOUT,
    )


def api_create_user(token, username, first_name, last_name, password, role):
    return requests.post(
        f"{API_URL}/users",
        json={"username": username, "first_name": first_name, "last_name": last_name,
              "password": password, "role": role},
        headers=auth_header(token),
        timeout=TIMEOUT,
    )


# ---------- session state ----------
# st.session_state keeps values for one browser tab between reruns.
# Streamlit reruns this whole file after every click, so the token,
# the user and the chat history have to live here.

def log_out(notice=None):
    for key in ("token", "user", "messages"):
        st.session_state.pop(key, None)
    if notice:
        st.session_state["notice"] = notice


# ---------- screens ----------

def login_screen():
    st.title("Workplace Copilot")
    st.caption("Ask questions about NovaTech HR policies.")

    notice = st.session_state.pop("notice", None)
    if notice:
        st.info(notice)

    with st.form("login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Log in")

    if submitted:
        try:
            r = api_login(username, password)
        except requests.RequestException:
            st.error(f"Cannot reach the API at {API_URL}. Is the uvicorn server running?")
            return

        if r.status_code == 401:
            st.error("Incorrect username or password.")
            return
        if r.status_code != 200:
            st.error(f"Login failed (status {r.status_code}).")
            return

        token = r.json()["access_token"]
        me = api_me(token)
        if me.status_code != 200:
            st.error("Logged in, but the server did not accept the token.")
            return

        st.session_state["token"] = token
        st.session_state["user"] = me.json()   # {"username": ..., "role": ...}
        st.session_state["messages"] = []
        st.rerun()

def show_message(msg):
    with st.chat_message(msg["role"]):
        if msg.get("kind") == "off_topic":
            st.warning(msg["content"])
        elif msg.get("kind") == "error":
            st.error(msg["content"])
        else:
            st.markdown(msg["content"])
        if msg.get("citations"):
            st.caption("Sources")
            for c in msg["citations"]:
                st.caption(f"- {c}")


# Friendly text for the rules that POST /users checks (FastAPI answers 422 when one is broken).
FIELD_RULES = {
    "username": "Username: 3 to 50 characters, lowercase letters, numbers, dot, underscore or hyphen.",
    "first_name": "First name cannot be empty (at most 50 characters).",
    "last_name": "Last name: at most 50 characters.",
    "password": "Password: 8 to 72 characters.",
    "role": "Role must be employee, manager or hr.",
}


def create_user_form():
    """Sidebar form for HR to add a user through POST /users."""
    with st.expander("Create user"):
        with st.form("create_user", clear_on_submit=True):
            username = st.text_input("Username", placeholder="for example rahul.s")
            first_name = st.text_input("First name")
            last_name = st.text_input("Last name (optional)")
            password = st.text_input("Password", type="password")
            role = st.selectbox("Role", ["employee", "manager", "hr"])
            submitted = st.form_submit_button("Create")

        if not submitted:
            return
        try:
            r = api_create_user(st.session_state["token"], username.strip(), first_name, last_name,
                                password, role)
        except requests.RequestException:
            st.error(f"Cannot reach the API at {API_URL}.")
            return

        if r.status_code == 201:
            new = r.json()
            st.success(f"User {new['username']} created ({new['role']}).")
        elif r.status_code == 401:
            log_out("Your session has expired. Please log in again.")
            st.rerun()
        elif r.status_code == 422:
            detail = r.json().get("detail")
            if isinstance(detail, str):                      # our own message
                st.error(detail)
            else:                                            # FastAPI's list of broken rules
                fields = {e["loc"][-1] for e in detail if e.get("loc")}
                for f in sorted(fields):
                    st.error(FIELD_RULES.get(f, f"Check the field: {f}"))
        else:                                                # 403, 409 and anything else
            st.error(r.json().get("detail", f"Could not create the user (status {r.status_code})."))


def chat_screen():
    user = st.session_state["user"]

    with st.sidebar:
        st.markdown(f"Logged in as **{user['username']}**")
        st.markdown(f"Role: `{user['role']}`")
        if st.button("Clear chat"):
            st.session_state["messages"] = []
            st.rerun()
        if st.button("Log out"):
            log_out()
            st.rerun()
        if user["role"] == "hr":                             # only HR sees the form
            st.divider()
            create_user_form()

    st.title("Workplace Copilot")
    st.subheader(f"Hello {user.get('first_name') or user['username']}!")

    for msg in st.session_state["messages"]:
        show_message(msg)

    question = st.chat_input("Ask about leave, work from home, travel, insurance...")
    if not question:
        return

    st.session_state["messages"].append({"role": "user", "content": question})
    show_message({"role": "user", "content": question})

    with st.spinner("Searching the policies..."):
        try:
            r = api_ask(question, st.session_state["token"])
        except requests.RequestException:
            r = None

    if r is None:
        reply = {"role": "assistant", "kind": "error",
                 "content": f"Cannot reach the API at {API_URL}. Is the uvicorn server running?"}
    elif r.status_code == 401:
        # token missing, invalid or expired (it lasts 60 minutes)
        log_out("Your session has expired. Please log in again.")
        st.rerun()
    elif r.status_code == 404:
        # off-topic question: the API sends the message in "detail"
        reply = {"role": "assistant", "kind": "off_topic", "content": r.json()["detail"]}
    elif r.status_code == 200:
        data = r.json()
        reply = {"role": "assistant", "kind": "answer",
                 "content": data["answer"], "citations": data.get("citations", [])}
    else:
        reply = {"role": "assistant", "kind": "error",
                 "content": f"Something went wrong (status {r.status_code}). Please try again."}

    st.session_state["messages"].append(reply)
    st.rerun()


# ---------- main ----------

if "token" in st.session_state:
    chat_screen()
else:
    login_screen()
