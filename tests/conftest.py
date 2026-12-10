import pytest


@pytest.fixture(autouse=True)
def isolated_database(monkeypatch, tmp_path):
    monkeypatch.setenv("HETERO_DB_PATH", str(tmp_path / "test.sqlite3"))
