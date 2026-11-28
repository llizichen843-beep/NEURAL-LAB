from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_tools_are_allowlisted():
    response = client.get("/tools")
    assert response.status_code == 200
    assert response.json()["allowed_tools"] == ["calculator", "knowledge_search"]


def test_agent_calculator():
    response = client.post("/agent", json={"task": "计算 12 * 8"})
    assert response.status_code == 200
    assert response.json()["result"] == "96"
