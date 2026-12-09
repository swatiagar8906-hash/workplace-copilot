from typing import Literal

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from app.auth import (TOKEN_MINUTES, check_config, create_token, decode_token, hash_password,
                      verify_login)
from app.db import create_user, get_user, init_db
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


class CreateUserRequest(BaseModel):
    # lowercase only, so "Rahul" and "rahul" cannot become two different accounts
    username: str = Field(min_length=3, max_length=50, pattern=r"^[a-z0-9._-]+$")
    first_name: str = Field(min_length=1, max_length=50)
    last_name: str = Field(default="", max_length=50)       # optional: some people use one name
    password: str = Field(min_length=8, max_length=72)
    role: Literal["employee", "manager", "hr"]


class UserOut(BaseModel):
    # what /users sends back: never the password or its hash
    id: int
    username: str
    first_name: str
    last_name: str
    role: str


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
    # username and role come from the signed token; the first name is read from the
    # database, so a corrected name shows at once (a token keeps its data for 60 minutes)
    row = get_user(user["username"])
    return {**user, "first_name": row.first_name if row else ""}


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


@app.post(
    "/users",
    status_code=201,
    response_model=UserOut,
    responses={
        401: {"description": "Missing, invalid or expired token"},
        403: {"description": "Only HR can create users"},
        409: {"description": "The username is already taken"},
    },
)
def add_user(req: CreateUserRequest, user: dict = Depends(current_user)):
    # 403 is fine here: everyone knows that creating accounts is an HR task,
    # so refusing it reveals nothing (unlike restricted policy questions)
    if user["role"] != "hr":
        raise HTTPException(status_code=403, detail="Only HR can create users.")
    if len(req.password.encode()) > 72:    # bcrypt reads at most 72 bytes
        raise HTTPException(status_code=422, detail="The password is too long (at most 72 bytes).")

    first_name, last_name = req.first_name.strip(), req.last_name.strip()
    if not first_name:                     # only spaces is not a name
        raise HTTPException(status_code=422, detail="The first name cannot be empty.")

    new = create_user(req.username, first_name, last_name, hash_password(req.password), req.role)
    if new is None:
        raise HTTPException(status_code=409, detail="This username is already taken. Please choose another one.")
    return UserOut(id=new.id, username=new.username, first_name=new.first_name,
                   last_name=new.last_name, role=new.role)
