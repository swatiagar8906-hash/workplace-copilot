"""Login helpers: password check against the users database, and JWT tokens.

The role of a request comes from the signed token created here, never from the
request body. Nothing in this file imports the RAG code, so it loads fast.
"""
import os
from datetime import datetime, timedelta, timezone
from typing import Optional

import bcrypt
import jwt
from dotenv import load_dotenv

from app.db import DEMO_USERS, get_user

load_dotenv()

ALGORITHM = "HS256"
TOKEN_MINUTES = 60

# Users live in the database (app/db.py). This hash is checked when the username
# does not exist, so a wrong username and a wrong password take about the same time
# and look the same to the caller.
_DUMMY_HASH = DEMO_USERS[0][3].encode()


def _secret() -> str:
    secret = os.getenv("JWT_SECRET", "")
    if len(secret) < 32:
        raise RuntimeError(
            "JWT_SECRET is missing or shorter than 32 characters. "
            "Add JWT_SECRET=<a long random string> to the .env file."
        )
    return secret


def check_config() -> None:
    """Call once at startup: stops the server early if JWT_SECRET is not set."""
    _secret()


def verify_login(username: str, password: str) -> Optional[dict]:
    """Return {"username", "role"} if the login is correct, otherwise None."""
    pw = password.encode()
    if len(pw) > 72:                       # bcrypt only reads the first 72 bytes
        return None
    user = get_user(username)              # from the users table, or None
    stored = user.password_hash.encode() if user else _DUMMY_HASH
    ok = bcrypt.checkpw(pw, stored)
    if user and ok:
        return {"username": user.username, "role": user.role}
    return None


def hash_password(password: str) -> str:
    """bcrypt hash of a new password (cost 12). The password itself is never stored."""
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt(rounds=12)).decode()


def create_token(username: str, role: str, minutes: int = TOKEN_MINUTES) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": username,
        "role": role,
        "iat": now,
        "exp": now + timedelta(minutes=minutes),
    }
    return jwt.encode(payload, _secret(), algorithm=ALGORITHM)


def decode_token(token: str) -> Optional[dict]:
    """Return {"username", "role"} for a valid, unexpired token, otherwise None."""
    try:
        data = jwt.decode(
            token,
            _secret(),
            algorithms=[ALGORITHM],        # fixed list: a token cannot choose "none"
            options={"require": ["exp", "sub", "role"]},
        )
    except jwt.PyJWTError:
        return None
    return {"username": data["sub"], "role": data["role"]}
