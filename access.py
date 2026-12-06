import os
from dataclasses import dataclass
from hmac import compare_digest
from secrets import token_urlsafe
from time import monotonic
from typing import Annotated, Literal
from urllib.parse import urlsplit
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field, StringConstraints


COOKIE = "hetero_session"
INVITE_TTL = 3600
SESSION_TTL = 24 * 3600
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=48)]
router = APIRouter()


class UserProfile(BaseModel):
    name: Name


class InvitationClaim(UserProfile):
    token: str = Field(min_length=30, max_length=128)


class AdminLogin(BaseModel):
    token: str = Field(min_length=1, max_length=512)


@dataclass(frozen=True)
class Principal:
    role: Literal["admin", "member", "guest"]
    user_id: str | None = None


LOCAL_ADMIN = Principal("admin")
GUEST = Principal("guest")


class Access:
    """Хранит одноразовые приглашения и сеансы браузеров в памяти сервера."""

    def __init__(self):
        self.admin_token = os.environ.get("HETERO_ADMIN_TOKEN")
        self.published_bind = os.environ.get("HETERO_PUBLISHED_BIND")
        if self.published_bind not in (None, "127.0.0.1", "::1", "[::1]", "localhost") and not self.admin_token:
            raise ValueError("Для публикации панели в сети задай HETERO_ADMIN_TOKEN.")
        self.public_url = os.environ.get("HETERO_PUBLIC_URL", "").rstrip("/")
        if self.public_url:
            url = urlsplit(self.public_url)
            if url.scheme not in ("http", "https") or not url.netloc or url.path or url.query or url.fragment:
                raise ValueError("HETERO_PUBLIC_URL должен содержать только схему, адрес и порт.")
        self.invites: dict[str, float] = {}
        self.sessions: dict[str, tuple[Principal, float]] = {}

    def principal(self, request):
        token = request.cookies.get(COOKIE, "")
        session = self.sessions.get(token)
        if session:
            actor, expires_at = session
            if monotonic() < expires_at and (actor.user_id is None or actor.user_id in request.app.state.users):
                return actor
            self.sessions.pop(token, None)
        hostname = request.client.host if request.client else None
        local_demo = self.published_bind in ("127.0.0.1", "::1", "[::1]", "localhost")
        if not self.admin_token and (local_demo or hostname in ("127.0.0.1", "::1")):
            return LOCAL_ADMIN
        return GUEST

    def start_session(self, request, response, principal):
        now = monotonic()
        self.sessions = {key: session for key, session in self.sessions.items() if session[1] > now}
        self.sessions.pop(request.cookies.get(COOKIE, ""), None)
        token = token_urlsafe(32)
        self.sessions[token] = (principal, now + SESSION_TTL)
        response.set_cookie(
            COOKIE, token, max_age=SESSION_TTL, httponly=True, samesite="strict",
            secure=request.url.scheme == "https" or self.public_url.startswith("https://"),
        )


def require_session(request: Request):
    actor = request.app.state.access.principal(request)
    if actor.role == "guest":
        raise HTTPException(401, "Войди или открой ссылку-приглашение.")
    return actor


def require_admin(request: Request):
    actor = require_session(request)
    if actor.role != "admin":
        raise HTTPException(403, "Действие доступно владельцу панели.")
    return actor


def session_view(request, actor):
    profile = request.app.state.users.get(actor.user_id)
    return {
        "role": actor.role, "user_id": actor.user_id, "name": profile.name if profile else None,
        "can_logout": actor.role == "member" or bool(request.app.state.access.admin_token and actor.role == "admin"),
    }


@router.get("/session")
async def get_session(request: Request):
    return session_view(request, request.app.state.access.principal(request))


@router.post("/session/admin")
async def login_admin(credentials: AdminLogin, request: Request, response: Response):
    access = request.app.state.access
    expected = access.admin_token
    if not expected or not compare_digest(credentials.token.encode(), expected.encode()):
        raise HTTPException(401, "Неверный ключ владельца.")
    access.start_session(request, response, LOCAL_ADMIN)
    return session_view(request, LOCAL_ADMIN)


@router.delete("/session", status_code=204)
async def logout(request: Request, response: Response):
    request.app.state.access.sessions.pop(request.cookies.get(COOKIE, ""), None)
    response.delete_cookie(COOKIE)


@router.post("/invites", status_code=201)
async def create_invite(request: Request):
    require_admin(request)
    access = request.app.state.access
    now = monotonic()
    access.invites = {key: expires for key, expires in access.invites.items() if expires > now}
    if len(access.invites) >= 64:
        raise HTTPException(429, "Слишком много действующих приглашений.")
    token = token_urlsafe(32)
    access.invites[token] = now + INVITE_TTL
    base = access.public_url or str(request.base_url).rstrip("/")
    # Фрагмент URL читается браузером и не отправляется как часть HTTP-адреса.
    return {"url": f"{base}/#invite={token}", "expires_in": INVITE_TTL}


@router.post("/invites/claim", status_code=201)
async def claim_invite(claim: InvitationClaim, request: Request, response: Response):
    access = request.app.state.access
    expires_at = access.invites.pop(claim.token, None)
    if expires_at is None or expires_at <= monotonic():
        raise HTTPException(410, "Ссылка истекла или уже использована.")
    user_id = uuid4().hex
    request.app.state.users[user_id] = UserProfile(name=claim.name)
    principal = Principal("member", user_id)
    access.start_session(request, response, principal)
    return session_view(request, principal)
