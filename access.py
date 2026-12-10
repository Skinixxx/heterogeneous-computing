import hashlib
import os
import sqlite3
from dataclasses import dataclass
from hmac import compare_digest
from secrets import token_hex, token_urlsafe
from time import time
from typing import Annotated, Literal
from urllib.parse import urlsplit
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field, StringConstraints


COOKIE = "hetero_session"
INVITE_TTL = 3600
SESSION_TTL = 24 * 3600
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=48)]
Login = Annotated[str, StringConstraints(strip_whitespace=True, to_lower=True, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{2,31}$")]
Password = Annotated[str, StringConstraints(min_length=10, max_length=128)]
router = APIRouter()


class UserProfile(BaseModel):
    name: Name


class Credentials(BaseModel):
    login: Login
    password: Password


class Registration(Credentials, UserProfile):
    token: str = Field(default="", max_length=512)


class InvitationClaim(Registration):
    token: str = Field(min_length=30, max_length=128)


class AdminLogin(BaseModel):
    token: str = Field(min_length=1, max_length=512)


@dataclass(frozen=True)
class Principal:
    role: Literal["admin", "user", "guest"]
    user_id: str | None = None


LOCAL_ADMIN = Principal("admin")
GUEST = Principal("guest")


def digest_token(token):
    return hashlib.sha256(token.encode()).hexdigest()


def hash_password(password, salt=None):
    salt = salt or token_hex(16)
    derived = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=32768, r=8, p=3, maxmem=64 * 1024 * 1024)
    return f"scrypt${salt}${derived.hex()}"


# Даже неизвестный логин проходит ту же дорогостоящую проверку пароля.
DUMMY_PASSWORD = hash_password(token_urlsafe(32))


def verify_password(password, encoded):
    _, salt, _ = encoded.split("$")
    return compare_digest(hash_password(password, salt), encoded)


class Access:
    def __init__(self, store):
        self.store = store
        self.admin_token = os.environ.get("HETERO_ADMIN_TOKEN")
        self.published_bind = os.environ.get("HETERO_PUBLISHED_BIND")
        self.public_url = os.environ.get("HETERO_PUBLIC_URL", "").rstrip("/")
        if self.public_url:
            url = urlsplit(self.public_url)
            if url.scheme not in ("http", "https") or not url.netloc or url.path or url.query or url.fragment:
                raise ValueError("HETERO_PUBLIC_URL должен содержать только схему, адрес и порт.")
        self.failures = {}

    @property
    def setup_required(self):
        return not self.store.rows("SELECT id FROM users WHERE role='admin' LIMIT 1")

    def local_setup(self, request):
        host = request.client.host if request.client else None
        return self.published_bind in ("127.0.0.1", "::1", "[::1]", "localhost") or host in ("127.0.0.1", "::1")

    def check_setup_access(self, request, token):
        allowed = self.local_setup(request) or bool(self.admin_token and compare_digest(token.encode(), self.admin_token.encode()))
        if not allowed:
            raise HTTPException(403, "Создай администратора на сервере через localhost или укажи ключ владельца.")

    def principal(self, request):
        token = request.cookies.get(COOKIE, "")
        rows = self.store.rows(
            "SELECT sessions.user_id, sessions.role FROM sessions "
            "LEFT JOIN users ON users.id=sessions.user_id "
            "WHERE token=? AND expires>? AND (sessions.user_id IS NULL OR users.id IS NOT NULL)",
            (digest_token(token), time()),
        )
        return Principal(rows[0]["role"], rows[0]["user_id"]) if rows else GUEST

    def start_session(self, request, response, principal):
        self.store.execute("DELETE FROM sessions WHERE expires<? OR token=?",
                           (time(), digest_token(request.cookies.get(COOKIE, ""))))
        token = token_urlsafe(32)
        self.store.execute("INSERT INTO sessions VALUES (?, ?, ?, ?)",
                           (digest_token(token), principal.user_id, principal.role, time() + SESSION_TTL))
        response.set_cookie(
            COOKIE, token, max_age=SESSION_TTL, httponly=True, samesite="strict",
            secure=request.url.scheme == "https" or self.public_url.startswith("https://"),
        )

    def check_login_limit(self, request):
        now = time()
        self.failures = {host: attempts for host, attempts in self.failures.items() if attempts[1] > now}
        host = request.client.host if request.client else "unknown"
        attempts, deadline = self.failures.get(host, (0, now + 300))
        if attempts >= 10:
            raise HTTPException(429, "Слишком много попыток входа. Повтори через пять минут.")
        self.failures[host] = (attempts + 1, deadline)
        return host


def require_session(request: Request):
    actor = request.app.state.access.principal(request)
    if actor.role == "guest":
        raise HTTPException(401, "Войди или зарегистрируйся по приглашению.")
    return actor


def require_admin(request: Request):
    actor = require_session(request)
    if actor.role != "admin":
        raise HTTPException(403, "Действие доступно администратору.")
    return actor


def session_view(request, actor):
    access = request.app.state.access
    rows = access.store.rows("SELECT name, login FROM users WHERE id=?", (actor.user_id,))
    return {
        "role": actor.role, "user_id": actor.user_id,
        "name": rows[0]["name"] if rows else None, "login": rows[0]["login"] if rows else None,
        "can_logout": actor.role != "guest", "setup_required": access.setup_required,
        "setup_key_required": bool(access.admin_token) and not access.local_setup(request),
    }


@router.get("/session")
async def get_session(request: Request):
    return session_view(request, request.app.state.access.principal(request))


def register_account(credentials, request, response, setup=False):
    access = request.app.state.access
    access.check_login_limit(request)
    if setup:
        access.check_setup_access(request, credentials.token)
    password = hash_password(credentials.password)
    user_id = uuid4().hex
    now = time()
    try:
        with access.store.transaction() as connection:
            if setup:
                if connection.execute("SELECT id FROM users WHERE role='admin'").fetchone():
                    raise HTTPException(409, "Администратор уже создан. Войди в свой аккаунт.")
            else:
                invitation = connection.execute(
                    "SELECT id FROM invites WHERE token=? AND expires>? AND revoked=0 AND used_at IS NULL",
                    (digest_token(credentials.token), now),
                ).fetchone()
                if invitation is None:
                    raise HTTPException(410, "Приглашение использовано, отозвано или истекло.")
            role = "admin" if setup else "user"
            connection.execute("INSERT INTO users VALUES (?, ?, ?, ?, ?)",
                               (user_id, credentials.name, credentials.login, password, role))
            if not setup:
                connection.execute("UPDATE invites SET used_by=?, used_at=? WHERE id=?",
                                   (user_id, now, invitation["id"]))
    except sqlite3.IntegrityError as error:
        raise HTTPException(409, "Этот логин уже занят.") from error
    request.app.state.users[user_id] = UserProfile(name=credentials.name)
    access.failures.pop(request.client.host if request.client else "unknown", None)
    principal = Principal(role, user_id)
    access.start_session(request, response, principal)
    return session_view(request, principal)


@router.post("/session/setup", status_code=201)
async def setup_admin(credentials: Registration, request: Request, response: Response):
    return register_account(credentials, request, response, setup=True)


@router.post("/session/login")
async def login(credentials: Credentials, request: Request, response: Response):
    access = request.app.state.access
    host = access.check_login_limit(request)
    rows = access.store.rows("SELECT * FROM users WHERE login=?", (credentials.login,))
    if not verify_password(credentials.password, rows[0]["password"] if rows else DUMMY_PASSWORD) or not rows:
        raise HTTPException(401, "Неверный логин или пароль.")
    access.failures.pop(host, None)
    principal = Principal(rows[0]["role"], rows[0]["id"])
    access.start_session(request, response, principal)
    return session_view(request, principal)


@router.post("/session/admin")
async def login_admin(credentials: AdminLogin, request: Request, response: Response):
    # Совместимость с CLI: ключ владельца сохраняется как способ доступа для скриптов.
    access = request.app.state.access
    access.check_login_limit(request)
    if not access.admin_token or not compare_digest(credentials.token.encode(), access.admin_token.encode()):
        raise HTTPException(401, "Неверный ключ владельца.")
    access.start_session(request, response, LOCAL_ADMIN)
    return session_view(request, LOCAL_ADMIN)


@router.delete("/session", status_code=204)
async def logout(request: Request, response: Response):
    request.app.state.access.store.execute("DELETE FROM sessions WHERE token=?",
                                         (digest_token(request.cookies.get(COOKIE, "")),))
    response.delete_cookie(COOKIE)


@router.post("/invites", status_code=201)
async def create_invite(request: Request):
    require_admin(request)
    access = request.app.state.access
    now = time()
    count = access.store.rows("SELECT COUNT(*) AS n FROM invites WHERE expires>? AND revoked=0 AND used_at IS NULL", (now,))[0]["n"]
    if count >= 64:
        raise HTTPException(429, "Слишком много действующих приглашений.")
    token = token_urlsafe(32)
    invite_id = uuid4().hex
    access.store.execute("INSERT INTO invites(id, token, created, expires) VALUES (?, ?, ?, ?)",
                         (invite_id, digest_token(token), now, now + INVITE_TTL))
    base = access.public_url or str(request.base_url).rstrip("/")
    return {"id": invite_id, "url": f"{base}/#invite={token}", "expires_in": INVITE_TTL}


@router.get("/invites")
async def list_invites(request: Request):
    require_admin(request)
    rows = request.app.state.access.store.rows(
        "SELECT invites.id, created, expires, revoked, used_at, users.name AS used_by "
        "FROM invites LEFT JOIN users ON users.id=invites.used_by ORDER BY created DESC LIMIT 100"
    )
    for row in rows:
        row["status"] = ("used" if row["used_at"] else "revoked" if row["revoked"]
                         else "expired" if row["expires"] <= time() else "pending")
    return rows


@router.delete("/invites/{invite_id}", status_code=204)
async def revoke_invite(invite_id: str, request: Request):
    require_admin(request)
    changed = request.app.state.access.store.execute(
        "UPDATE invites SET revoked=1 WHERE id=? AND used_at IS NULL AND revoked=0 AND expires>?",
        (invite_id, time()),
    )
    if not changed.rowcount:
        raise HTTPException(409, "Приглашение уже недействительно.")


@router.post("/invites/claim", status_code=201)
async def claim_invite(claim: InvitationClaim, request: Request, response: Response):
    return register_account(claim, request, response)
