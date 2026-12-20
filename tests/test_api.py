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
    assert response.json()["allowed_tools"] == ["calculator", "date_diff", "knowledge_search", "text_stats", "unit_convert"]


def test_agent_calculator():
    response = client.post("/agent", json={"task": "计算 12 * 8"})
    assert response.status_code == 200
    assert response.json()["result"] == "96"


def test_document_dedup_update_and_delete():
    payload = {"title": "接口测试文档", "text": "第一版内容讲的是橙子。"}
    created = client.post("/documents", json=payload)
    assert created.status_code == 200
    assert created.json()["status"] == "added"

    duplicate = client.post("/documents", json=payload)
    assert duplicate.json()["status"] == "unchanged"
    assert duplicate.json()["first_chunk_id"] == created.json()["first_chunk_id"]

    updated = client.put(
        "/documents",
        json={"title": "接口测试文档", "text": "第二版内容讲的是葡萄。"},
    )
    assert updated.status_code == 200
    assert updated.json()["status"] == "updated"

    results = client.post(
        "/retrieve", json={"query": "橙子", "top_k": 10}
    ).json()["results"]
    assert all("橙子" not in result["text"] for result in results)

    deleted = client.delete("/documents", params={"title": "接口测试文档"})
    assert deleted.status_code == 200
    assert deleted.json()["removed_chunks"] == 1

    missing = client.delete("/documents", params={"title": "接口测试文档"})
    assert missing.status_code == 404
