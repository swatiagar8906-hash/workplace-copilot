from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from app.auth import TOKEN_MINUTES, check_config, create_token, decode_token, verify_login
from app.db import init_db
from app.rag.generator import answer
from app.rag.retriever import ROLE_LEVEL, OFF_TOPIC

check_config()   # stop right away, with a clear message, if JWT_SECRET is missing
init_db()        # create the users table (and the demo users) if they do not exist yet

app = FastAPI(title="Workplace Copilot")

# auto_error=False so that a missing header gives our own 401 (not FastAPI's default)
bearer = HTTPBearer(auto_error=False)


class LoginRequest(BaseModel):
    username: str
    password: str


class AskRequest(BaseModel):
    question: str   # no role here: the role comes from the login token


def current_user(creds: HTTPAuthorizationCredentials = Depends(bearer)) -> dict:
    """Read the Bearer token and return {"username", "role"}, or answer 401."""
    unauthorized = HTTPException(
        status_code=401,
        detail="Invalid or missing token. Log in again.",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if creds is None:
        raise unauthorized
    user = decode_token(creds.credentials)
    if user is None or user["role"] not in ROLE_LEVEL:
        raise unauthorized
    return user


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post(
    "/login",
    responses={401: {"description": "Wrong username or password"}},
)
def login(req: LoginRequest):
    user = verify_login(req.username, req.password)
    if user is None:
        # same message for an unknown user and a wrong password
        raise HTTPException(status_code=401, detail="Incorrect username or password")
    token = create_token(user["username"], user["role"])
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in_minutes": TOKEN_MINUTES,
    }


@app.get(
    "/me",
    responses={401: {"description": "Missing, invalid or expired token"}},
)
def me(user: dict = Depends(current_user)):
    return user


@app.post(
    "/ask",
    responses={
        401: {"description": "Missing, invalid or expired token"},
        404: {"description": "The question is not about company policies"},
    },
)
def ask(req: AskRequest, user: dict = Depends(current_user)):
    result = answer(req.question, user["role"])

    # Off-topic question (nothing like it in any policy): 404 with the custom message.
    # Restricted questions are NOT handled here on purpose: they keep returning 200
    # with the normal "couldn't find" text, so nobody can tell a hidden section exists.
    if result["answer"] == OFF_TOPIC:
        raise HTTPException(status_code=404, detail=OFF_TOPIC)

    return result
