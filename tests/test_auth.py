"""Password checks and JWT tokens (app/auth.py). No server, no LLM."""
import time

import jwt
import pytest

from app.auth import _secret, create_token, decode_token, hash_password, verify_login
from fake_rag import DEMO

OTHER_SECRET = "some-other-secret-that-is-at-least-32-chars"


# ---------- login ----------

@pytest.mark.parametrize("username", ["emp1", "mgr1", "hr1"])
def test_demo_user_logs_in_with_the_right_role(username):
    password, role, _ = DEMO[username]
    assert verify_login(username, password) == {"username": username, "role": role}


def test_wrong_password_is_rejected():
    assert verify_login("hr1", "wrong") is None


def test_unknown_user_is_rejected():
    assert verify_login("nobody", "hr123") is None


def test_password_longer_than_72_bytes_is_rejected():
    assert verify_login("hr1", "x" * 100) is None


def test_hash_password_never_stores_the_password():
    h = hash_password("my-secret-pass")
    assert h.startswith("$2b$12$") and "my-secret-pass" not in h
    assert hash_password("my-secret-pass") != h          # a new random salt every time


# ---------- tokens ----------

def test_valid_token_decodes_to_the_right_user_and_role():
    assert decode_token(create_token("emp1", "employee")) == {"username": "emp1", "role": "employee"}


@pytest.mark.parametrize("bad", ["not.a.token", ""])
def test_garbage_token_is_rejected(bad):
    assert decode_token(bad) is None


def test_expired_token_is_rejected():
    assert decode_token(create_token("emp1", "employee", minutes=-1)) is None


# ---------- tampering ----------

def test_token_signed_with_another_secret_is_rejected():
    forged = jwt.encode({"sub": "emp1", "role": "hr", "exp": int(time.time()) + 600},
                        OTHER_SECRET, algorithm="HS256")
    assert decode_token(forged) is None


def test_token_with_algorithm_none_is_rejected():
    unsigned = jwt.encode({"sub": "emp1", "role": "hr", "exp": int(time.time()) + 600},
                          None, algorithm="none")
    assert decode_token(unsigned) is None


def test_token_with_a_broken_signature_is_rejected():
    head, body, sig = create_token("emp1", "employee").split(".")
    changed = "A" if sig[-2] != "A" else "B"            # change one character of the signature
    assert decode_token(f"{head}.{body}.{sig[:-2]}{changed}{sig[-1]}") is None


def test_token_without_an_expiry_time_is_rejected():
    no_exp = jwt.encode({"sub": "emp1", "role": "employee"}, _secret(), algorithm="HS256")
    assert decode_token(no_exp) is None
