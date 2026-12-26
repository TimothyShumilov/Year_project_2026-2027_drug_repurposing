import os
import secrets
from datetime import datetime
from time import time

import jwt
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from api.main import create_app


@pytest.fixture
def database(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("JWT_SECRET", secrets.token_hex(32))
    monkeypatch.setenv("JWT_TTL_MINUTES", "15")
    monkeypatch.setenv("API_USERNAME", "alice")
    monkeypatch.setenv("API_PASSWORD", secrets.token_hex(16))
    command.upgrade(Config("alembic.ini"), "head")


@pytest.fixture
def client(database):
    with TestClient(create_app()) as app_client:
        yield app_client


def login(client):
    credentials = {
        "username": os.environ["API_USERNAME"],
        "password": os.environ["API_PASSWORD"],
    }
    response = client.post("/token", json=credentials)
    assert response.status_code == 200
    data = response.json()
    assert data["token_type"] == "bearer"
    return {"Authorization": f"Bearer {data['access_token']}"}


@pytest.fixture
def auth(client):
    return login(client)


def token_claims(auth):
    token = auth["Authorization"].removeprefix("Bearer ")
    return jwt.decode(token, os.environ["JWT_SECRET"], algorithms=["HS256"])


def predict(client, auth, smiles="CCO", target_id="P00918"):
    payload = {"smiles": smiles, "target_id": target_id}
    response = client.post("/forward", headers=auth, json=payload)
    assert response.status_code == 200, response.text
    return response.json()


def history(client, auth, **params):
    response = client.get("/history", headers=auth, params=params)
    assert response.status_code == 200
    return response.json()


def test_public_info(client):
    response = client.get("/info")
    assert response.status_code == 200
    info = response.json()
    assert info["description"].strip()
    assert info["model"]
    assert {"P00918", "O00408", "O43570"} <= set(info["targets"])


def test_docs_expose_request_and_response_models(client):
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    for path, method in [("/info", "get"), ("/token", "post"), ("/forward", "post")]:
        operation = paths[path][method]
        response = operation["responses"]["200"]["content"]["application/json"]
        assert "$ref" in response["schema"]
        if method == "post":
            request = operation["requestBody"]["content"]["application/json"]
            assert "$ref" in request["schema"]


@pytest.mark.parametrize(
    "smiles, target_id, expected_pki",
    [
        ("CCO", "P00918", 4.3038454),
        ("CCO", "O00408", 7.4646568),
        ("CCN", "P00918", 4.4293532),
    ],
)
def test_forward_returns_model_prediction(client, auth, smiles, target_id, expected_pki):
    record = predict(client, auth, smiles, target_id)
    assert record["id"] > 0
    assert record["smiles"] == smiles
    assert record["target_id"] == target_id
    assert record["pki"] == pytest.approx(expected_pki, abs=1e-5)
    datetime.fromisoformat(record["created_at"].replace("Z", "+00:00"))
    assert history(client, auth) == [record]


def test_token_subject_and_lifetime(client):
    before = int(time())
    claims = token_claims(login(client))
    assert claims["sub"] == "alice"
    assert before + 15 * 60 <= claims["exp"] <= int(time()) + 15 * 60


def test_wrong_credentials(client):
    invalid_logins = [("alice", "wrong-password"), ("bob", os.environ["API_PASSWORD"])]
    for username, password in invalid_logins:
        response = client.post("/token", json={"username": username, "password": password})
        assert response.status_code == 401


@pytest.mark.parametrize("reason", ["missing", "malformed", "bad_signature", "expired"])
def test_unauthorized_requests_leave_history_unchanged(client, auth, reason):
    record = predict(client, auth)
    path = f"/history/{record['id']}"
    headers = {}
    if reason == "malformed":
        headers = {"Authorization": "Bearer invalid"}
    elif reason in {"bad_signature", "expired"}:
        claims = token_claims(auth)
        key = os.environ["JWT_SECRET"]
        if reason == "expired":
            claims["exp"] = int(time()) - 60
        else:
            key = secrets.token_hex(32)
        token = jwt.encode(claims, key, algorithm="HS256")
        headers = {"Authorization": f"Bearer {token}"}

    payload = {"smiles": "CCN", "target_id": "P00918"}
    assert client.post("/forward", json=payload, headers=headers).status_code == 401
    assert client.get("/history", headers=headers).status_code == 401
    assert client.get(path, headers=headers).status_code == 401
    assert client.delete(path, headers=headers).status_code == 401
    assert history(client, auth) == [record]


@pytest.mark.parametrize(
    "payload",
    [
        {"smiles": "CCO"},
        {"smiles": " ", "target_id": "P00918"},
        {"smiles": "C1CC", "target_id": "P00918"},
        {"smiles": "CCO", "target_id": "Z99999"},
    ],
)
def test_invalid_prediction_is_not_saved(client, auth, payload):
    assert client.post("/forward", json=payload, headers=auth).status_code == 422
    assert history(client, auth) == []


def test_history_filters_before_pagination(client, auth):
    oldest = predict(client, auth)
    predict(client, auth, target_id="O00408")
    middle = predict(client, auth, smiles="CCN")
    predict(client, auth, smiles="CCN", target_id="O00408")
    newest = predict(client, auth, smiles="CCC")

    first = history(client, auth, target_id="P00918", limit=2, offset=0)
    second = history(client, auth, target_id="P00918", limit=2, offset=2)
    assert first == [newest, middle]
    assert second == [oldest]
    assert history(client, auth, target_id="O43570") == []


@pytest.mark.parametrize(
    "params", [{"limit": 0}, {"limit": -1}, {"limit": 101}, {"offset": -1}]
)
def test_invalid_pagination(client, auth, params):
    assert client.get("/history", headers=auth, params=params).status_code == 422


def test_other_user_cannot_read_or_delete_prediction(client, auth, monkeypatch):
    record = predict(client, auth)
    path = f"/history/{record['id']}"
    monkeypatch.setenv("API_USERNAME", "bob")
    with TestClient(create_app()) as other:
        other_auth = login(other)
        assert history(other, other_auth) == []
        assert other.get(path, headers=other_auth).status_code == 403
        assert other.delete(path, headers=other_auth).status_code == 403
    assert history(client, auth) == [record]


def test_creation_and_deletion_survive_restart(database):
    with TestClient(create_app()) as client:
        auth = login(client)
        kept = predict(client, auth)
        removed = predict(client, auth, smiles="CCN")
        path = f"/history/{removed['id']}"

    with TestClient(create_app()) as client:
        assert history(client, auth) == [removed, kept]
        response = client.get(path, headers=auth)
        assert response.status_code == 200
        assert response.json() == removed
        assert client.delete(path, headers=auth).status_code == 204
        assert history(client, auth) == [kept]

    with TestClient(create_app()) as client:
        assert history(client, auth) == [kept]
        assert client.get(path, headers=auth).status_code == 404
        assert client.delete(path, headers=auth).status_code == 404
