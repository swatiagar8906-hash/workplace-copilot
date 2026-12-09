"""The API endpoints with the fake RAG (see fake_rag.py): login, /me, /ask.

These check the API's own rules: who is let in, which role reaches the RAG code,
and which status code comes back. The answers themselves come from the fake.
"""
import time

import jwt
import pytest

from fake_rag import DEMO, NO_ANSWER, OFF_TOPIC, auth

G5 = {"question": "What is the salary band for grade G5?"}


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


# ---------- login ----------

def test_login_with_a_wrong_password_is_401(client):
    assert client.post("/login", json={"username": "emp1", "password": "wrong"}).status_code == 401


def test_login_with_an_unknown_user_is_401(client):
    r = client.post("/login", json={"username": "nobody", "password": "employee123"})
    assert r.status_code == 401
    assert r.json()["detail"] == "Incorrect username or password"   # same text as a wrong password


@pytest.mark.parametrize("username", ["emp1", "mgr1", "hr1"])
def test_login_returns_a_bearer_token(client, username):
    r = client.post("/login", json={"username": username, "password": DEMO[username][0]})
    assert r.status_code == 200
    assert r.json()["token_type"] == "bearer" and r.json()["access_token"]


@pytest.mark.parametrize("username", ["emp1", "mgr1", "hr1"])
def test_me_shows_role_from_token_and_first_name(client, token, username):
    _, role, first_name = DEMO[username]
    r = client.get("/me", headers=auth(token(username)))
    assert r.json() == {"username": username, "role": role, "first_name": first_name}


# ---------- missing or bad tokens ----------

def test_ask_without_a_token_is_401(client):
    assert client.post("/ask", json=G5).status_code == 401


def test_me_without_a_token_is_401(client):
    assert client.get("/me").status_code == 401


def test_ask_with_a_garbage_token_is_401(client):
    assert client.post("/ask", json=G5, headers=auth("not.a.token")).status_code == 401


def test_ask_with_a_forged_hr_token_is_401(client, fake_calls):
    forged = jwt.encode({"sub": "emp1", "role": "hr", "exp": int(time.time()) + 600},
                        "some-other-secret-that-is-at-least-32-chars", algorithm="HS256")
    assert client.post("/ask", json=G5, headers=auth(forged)).status_code == 401
    assert fake_calls == []                    # the RAG code was never reached


# ---------- the role comes from the token only ----------

def test_role_reaching_rag_comes_from_the_token(client, token, fake_calls):
    client.post("/ask", json=G5, headers=auth(token("mgr1")))
    assert fake_calls == [(G5["question"], "manager")]


def test_role_in_the_body_is_ignored(client, token, fake_calls):
    r = client.post("/ask", json={**G5, "role": "hr"}, headers=auth(token("emp1")))
    assert fake_calls == [(G5["question"], "employee")]
    assert "19,00,000" not in r.text


# ---------- status codes for the answers ----------

def test_restricted_question_is_200_with_the_no_answer_message(client, token):
    r = client.post("/ask", json=G5, headers=auth(token("emp1")))
    assert r.status_code == 200 and r.json()["answer"] == NO_ANSWER   # not 403: nothing hidden is revealed


def test_hr_gets_the_answer(client, token):
    r = client.post("/ask", json=G5, headers=auth(token("hr1")))
    assert r.status_code == 200 and "19,00,000" in r.json()["answer"]


def test_off_topic_question_is_404_with_the_message(client, token):
    r = client.post("/ask", json={"question": "What is the weather today?"}, headers=auth(token("emp1")))
    assert r.status_code == 404 and r.json()["detail"] == OFF_TOPIC
