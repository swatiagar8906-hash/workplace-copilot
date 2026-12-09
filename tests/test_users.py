"""POST /users: only HR can create users (temporary database, no LLM)."""
import pytest

from fake_rag import auth


def new_user(username, **changes):
    user = {"username": username, "first_name": "Rahul", "last_name": "Sharma",
            "password": "rahul-pass-1", "role": "employee"}
    return {**user, **changes}


# ---------- who may create users ----------

def test_without_a_token_is_401(client):
    assert client.post("/users", json=new_user("u.none")).status_code == 401


@pytest.mark.parametrize("username", ["emp1", "mgr1"])
def test_employee_and_manager_get_403(client, token, username):
    r = client.post("/users", json=new_user("u.denied"), headers=auth(token(username)))
    assert r.status_code == 403


# ---------- HR creates a user ----------

def test_hr_creates_a_user_and_the_reply_has_no_hash(client, token):
    r = client.post("/users", json=new_user("rahul.s"), headers=auth(token("hr1")))
    assert r.status_code == 201
    body = r.json()
    assert {k: body[k] for k in ("username", "first_name", "last_name", "role")} == \
        {"username": "rahul.s", "first_name": "Rahul", "last_name": "Sharma", "role": "employee"}
    assert "password" not in body and "password_hash" not in body
    assert "rahul-pass-1" not in r.text and "$2b$" not in r.text


def test_new_user_can_log_in_with_the_right_role(client, token):
    client.post("/users", json=new_user("neha.m", first_name="Neha", role="manager"),
                headers=auth(token("hr1")))
    r = client.post("/login", json={"username": "neha.m", "password": "rahul-pass-1"})
    assert r.status_code == 200
    me = client.get("/me", headers=auth(r.json()["access_token"])).json()
    assert me == {"username": "neha.m", "role": "manager", "first_name": "Neha"}
    assert client.post("/login", json={"username": "neha.m", "password": "wrong-pass"}).status_code == 401


def test_last_name_is_optional(client, token):
    user = new_user("ramesh", first_name="Ramesh")
    del user["last_name"]
    r = client.post("/users", json=user, headers=auth(token("hr1")))
    assert r.status_code == 201 and r.json()["last_name"] == ""


def test_taken_username_is_409(client, token):
    hr = auth(token("hr1"))
    assert client.post("/users", json=new_user("dup.user"), headers=hr).status_code == 201
    r = client.post("/users", json=new_user("dup.user"), headers=hr)
    assert r.status_code == 409 and "already taken" in r.json()["detail"]


# ---------- rules on the request (422) ----------

@pytest.mark.parametrize("changes", [
    {"role": "admin"},                 # unknown role
    {"password": "short"},             # under 8 characters
    {"username": "Priya"},             # uppercase letter
    {"username": "ab"},                # under 3 characters
    {"username": "priya n"},           # space
    {"first_name": ""},                # empty first name
    {"first_name": "   "},             # only spaces
])
def test_broken_rule_is_422(client, token, changes):
    user = new_user("priya", **{k: v for k, v in changes.items() if k != "username"})
    if "username" in changes:
        user["username"] = changes["username"]
    r = client.post("/users", json=user, headers=auth(token("hr1")))
    assert r.status_code == 422
