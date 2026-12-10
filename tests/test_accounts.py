import asyncio
import re
from concurrent.futures import ThreadPoolExecutor
from time import time
from urllib.parse import urlsplit

import pytest
from fastapi import HTTPException, Response
from pydantic import ValidationError

import app as backend
from access import (
    Credentials, InvitationClaim, Registration, claim_invite, create_invite, get_session,
    list_invites, login, logout, require_session, revoke_invite, setup_admin,
)
from test_access import browser_request


def account(login="apollo", **changes):
    return Registration(**{"name": "Аполлон", "login": login, "password": "valid-password-123", **changes})


def claim(invitation, login="member", **changes):
    token = urlsplit(invitation["url"]).fragment.removeprefix("invite=")
    return InvitationClaim(**{**account(login).model_dump(), "token": token, **changes})


@pytest.fixture
def no_hardware(monkeypatch):
    monkeypatch.delenv("HETERO_ADMIN_TOKEN", raising=False)
    monkeypatch.delenv("HETERO_PUBLISHED_BIND", raising=False)
    monkeypatch.setattr(backend, "detect_gpu", lambda: (None, "Нет GPU"))
    monkeypatch.setattr(backend, "detect_fpga_simulator", lambda: None)


def test_setup_login_logout_and_restart_keep_account_and_history(no_hardware):
    async def verify():
        admin_cookie = Response()
        async with backend.lifespan(backend.app):
            guest = browser_request()
            assert (await get_session(guest))["setup_required"]
            with pytest.raises(HTTPException) as unauthenticated:
                require_session(guest)
            assert unauthenticated.value.status_code == 401
            owner = await setup_admin(account(), guest, admin_cookie)
            assert owner["role"] == "admin" and owner["login"] == "apollo"
            admin = require_session(browser_request(admin_cookie))
            assert not (await get_session(guest))["setup_required"]
            with pytest.raises(HTTPException) as duplicate:
                await setup_admin(account("second"), guest, Response())
            assert duplicate.value.status_code == 409
            created = await backend.create_job(backend.JobRequest(size=10, chunk_size=4, user_id=admin.user_id), Response(), admin)
            await asyncio.wait_for(backend.app.state.job_queue.join(), timeout=3)
            password = backend.app.state.store.rows("SELECT password FROM users WHERE login='apollo'")[0]["password"]
            assert password.startswith("scrypt$") and "valid-password" not in password

        async with backend.lifespan(backend.app):
            assert not (await get_session(browser_request()))["setup_required"]
            admin = require_session(browser_request(admin_cookie))
            result = await backend.get_job(created["job_id"], admin)
            assert result["verified"] and result["status"] == "done"
            assert result["result_preview"] == [i * 11 for i in range(10)]
            assert len(await backend.list_jobs(admin.user_id, admin)) == 1
            assert len(await backend.get_users(admin)) == 2
            reply = Response()
            await login(Credentials(login="APOLLO", password="valid-password-123"), browser_request(), reply)
            assert require_session(browser_request(reply)).role == "admin"
            await logout(browser_request(reply), Response())
            with pytest.raises(HTTPException):
                require_session(browser_request(reply))
            with pytest.raises(HTTPException) as wrong:
                await login(Credentials(login="apollo", password="wrong-password-123"), browser_request(), Response())
            assert wrong.value.status_code == 401

    asyncio.run(verify())


def test_invite_permissions_revoke_duplicate_login_expiry_and_restart(no_hardware):
    async def verify():
        cookie = Response()
        member_cookie = Response()
        async with backend.lifespan(backend.app):
            await setup_admin(account(), browser_request(), cookie)
            admin = browser_request(cookie)
            invitation = await create_invite(admin)
            with pytest.raises(HTTPException) as taken:
                await claim_invite(claim(invitation, "apollo"), browser_request(), Response())
            assert taken.value.status_code == 409
            member = await claim_invite(claim(invitation), browser_request(), member_cookie)
            assert member["role"] == "user"
            principal = require_session(browser_request(member_cookie))
            assert [row["id"] for row in await backend.get_users(principal)] == [principal.user_id]
            for action in (create_invite(browser_request(member_cookie)), list_invites(browser_request(member_cookie))):
                with pytest.raises(HTTPException) as forbidden:
                    await action
                assert forbidden.value.status_code == 403
            with pytest.raises(HTTPException) as reused:
                await claim_invite(claim(invitation, "another"), browser_request(), Response())
            assert reused.value.status_code == 410
            revoked = await create_invite(admin)
            await revoke_invite(revoked["id"], admin)
            with pytest.raises(HTTPException) as revoked_error:
                await claim_invite(claim(revoked), browser_request(), Response())
            assert revoked_error.value.status_code == 410
            expired = await create_invite(admin)
            backend.app.state.store.execute("UPDATE invites SET expires=? WHERE id=?", (time() - 1, expired["id"]))
            with pytest.raises(HTTPException) as expired_error:
                await claim_invite(claim(expired), browser_request(), Response())
            assert expired_error.value.status_code == 410
            pending = await create_invite(admin)
            states = {row["id"]: row["status"] for row in await list_invites(admin)}
            assert states == {invitation["id"]: "used", revoked["id"]: "revoked", expired["id"]: "expired", pending["id"]: "pending"}
            # Подмена отправителя не даёт пользователю доступа к чужим заданиям.
            own = await backend.create_job(backend.JobRequest(size=2, chunk_size=1, user_id="local"), Response(), principal)
            assert own["parameters"].user_id == principal.user_id
            foreign = await backend.create_job(backend.JobRequest(size=3, chunk_size=1), Response())
            with pytest.raises(HTTPException) as hidden:
                await backend.get_job(foreign["job_id"], principal)
            assert hidden.value.status_code == 404
            assert len(await backend.list_jobs("local", principal)) == 1

        async with backend.lifespan(backend.app):
            assert len(await list_invites(browser_request(cookie))) == 4
            reply = Response()
            assert (await login(Credentials(login="member", password="valid-password-123"), browser_request(), reply))["role"] == "user"
            new_user = await claim_invite(claim(pending, "new-user"), browser_request(), Response())
            assert new_user["role"] == "user"

    asyncio.run(verify())


def test_remote_cannot_claim_initial_admin_and_login_is_throttled(no_hardware):
    async def verify():
        async with backend.lifespan(backend.app):
            with pytest.raises(HTTPException) as forbidden:
                await setup_admin(account(), browser_request(host="192.0.2.1"), Response())
            assert forbidden.value.status_code == 403
            for _ in range(10):
                with pytest.raises(HTTPException) as wrong:
                    await login(Credentials(login="unknown", password="valid-password-123"), browser_request(), Response())
                assert wrong.value.status_code == 401
            with pytest.raises(HTTPException) as throttled:
                await login(Credentials(login="unknown", password="valid-password-123"), browser_request(), Response())
            assert throttled.value.status_code == 429

    asyncio.run(verify())


def test_interrupted_jobs_are_recovered_as_failed(no_hardware):
    async def verify():
        async with backend.lifespan(backend.app):
            job = backend.Job("interrupted", 1, {}, status="running", request=backend.JobRequest(size=1, chunk_size=1))
            backend.app.state.store.save_job(job)
        async with backend.lifespan(backend.app):
            recovered = await backend.get_job("interrupted")
            assert recovered["status"] == "failed" and "перезапуском" in recovered["error"]

    asyncio.run(verify())


@pytest.mark.parametrize("changes", [{"login": "ab"}, {"login": "bad space"}, {"password": "short"}, {"name": "  "}])
def test_invalid_registration(changes):
    with pytest.raises(ValidationError):
        account(**changes)


def test_storage_supports_fastapi_dependency_threads(tmp_path):
    from storage import Store

    store = Store(str(tmp_path / "threaded.sqlite3"))
    try:
        with ThreadPoolExecutor(max_workers=2) as workers:
            workers.submit(store.execute, "INSERT INTO users(id, name) VALUES ('thread', 'Профиль')").result()
            assert workers.submit(store.rows, "SELECT name FROM users").result() == [{"name": "Профиль"}]
    finally:
        store.close()


def test_html_invalidates_cached_assets_when_a_build_changes(no_hardware, monkeypatch, tmp_path):
    web = tmp_path / "web"
    assets = web / "assets"
    assets.mkdir(parents=True)
    (web / "index.html").write_text('<link href="/assets/dashboard.css"><script src="/assets/dashboard.js"></script>')
    (assets / "dashboard.js").write_text("// first build")
    (assets / "dashboard.css").write_text("body {}")
    monkeypatch.setattr(backend, "WEB", web)

    async def render():
        async with backend.lifespan(backend.app):
            response = await backend.index()
            assert response.headers["cache-control"] == "no-store"
            return re.findall(r'/assets/[^"\s]+', response.body.decode())

    first = asyncio.run(render())
    (assets / "dashboard.js").write_text("// new build")
    second = asyncio.run(render())
    assert first[0] == second[0]  # Неизменившийся CSS остаётся по тому же адресу.
    assert first[1] != second[1]  # Старый закэшированный JS больше не используется.
    assert all("?v=" in url for url in second)
