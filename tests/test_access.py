import asyncio
from http.cookies import SimpleCookie
from urllib.parse import urlsplit

import pytest
from fastapi import HTTPException, Request, Response

import app as backend
from access import COOKIE, AdminLogin, InvitationClaim, claim_invite, create_invite, login_admin, require_session


def browser_request(response=None, host="127.0.0.1"):
    headers = [(b"host", b"127.0.0.1:8000")]
    if response is not None:
        jar = SimpleCookie(response.headers["set-cookie"])
        headers.append((b"cookie", f"{COOKIE}={jar[COOKIE].value}".encode()))
        assert jar[COOKIE]["httponly"] and jar[COOKIE]["samesite"] == "strict"
    return Request({
        "type": "http", "method": "POST", "scheme": "http", "path": "/test", "headers": headers,
        "client": (host, 17000), "app": backend.app,
    })


def test_invitation_creates_one_profile_and_limits_jobs_to_owner(monkeypatch):
    async def verify():
        monkeypatch.setenv("HETERO_ADMIN_TOKEN", "test-owner-key")
        monkeypatch.setenv("HETERO_PUBLIC_URL", "http://192.0.2.10:8000")
        monkeypatch.setattr(backend, "detect_gpu", lambda: (None, None))
        monkeypatch.setattr(backend, "detect_fpga_simulator", lambda: None)
        async with backend.lifespan(backend.app):
            with pytest.raises(HTTPException) as guest:
                await create_invite(browser_request())
            assert guest.value.status_code == 401

            admin = Response()
            await login_admin(AdminLogin(token="test-owner-key"), browser_request(), admin)
            invitation = await create_invite(browser_request(admin))
            parsed = urlsplit(invitation["url"])
            assert parsed.netloc == "192.0.2.10:8000"
            claim = InvitationClaim(name="Ирина", login="irina", password="test-password-123", token=parsed.fragment.removeprefix("invite="))
            reply = Response()
            member = await claim_invite(claim, browser_request(), reply)
            principal = require_session(browser_request(reply))
            assert principal.user_id == member["user_id"]
            with pytest.raises(HTTPException) as reused:
                await claim_invite(claim, browser_request(), Response())
            assert reused.value.status_code == 410
            with pytest.raises(HTTPException) as forbidden:
                await create_invite(browser_request(reply))
            assert forbidden.value.status_code == 403

            await backend.create_job(backend.JobRequest(size=1, chunk_size=1), Response())
            created = await backend.create_job(backend.JobRequest(size=2, chunk_size=1), Response(), principal)
            assert created["parameters"].user_id == member["user_id"]
            assert [job["job_id"] for job in await backend.list_jobs(actor=principal)] == [created["job_id"]]

    asyncio.run(verify())
