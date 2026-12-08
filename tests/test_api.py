"""FastAPI 路由冒烟测试。"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.core.config import get_settings


@pytest.mark.parametrize("endpoint", ["job", "cancel", "session"])
def test_legacy_final_answer_error_is_redacted_on_read(monkeypatch, endpoint):
    from app.api import routes_review
    from app.services.research_session_store import ResearchSessionStore
    from app.services.research_artifact_service import ResearchArtifactService
    from app.services.research_job_service import ResearchJobService

    detail = "INTERNAL_FINAL_ANSWER_ERROR"
    raw_error = f"final_answer: {detail}"
    stored = {
        "answer": f"执行过程中出现错误：{raw_error}",
        "errors": [{"code": "search_results_empty", "message": ""}, raw_error],
        "steps": [{"step_name": "final_answer", "status": "failed",
                   "error": detail, "input_data": {"errors": [raw_error]}}],
        "research_state": {"main_agent_trajectory": [detail]},
    }
    if endpoint == "session":
        monkeypatch.setattr(ResearchSessionStore, "get", lambda *_: {
            "status": "completed", "state": {"result_snapshot": stored},
        })
        monkeypatch.setattr(ResearchArtifactService, "read_published_delivery", lambda *a, **kw: None)
        response = routes_review.get_research_session_api("session", db=None)
    else:
        action = "get" if endpoint == "job" else "cancel"
        monkeypatch.setattr(ResearchJobService, action, lambda *_: {"result": stored})
        route = routes_review.get_research_job_api if endpoint == "job" else routes_review.cancel_research_job_api
        response = route("job", db=None)

    result = response.data["result"]
    assert detail not in str(result)
    assert result["errors"][0]["code"] == "search_results_empty"
    assert result["errors"][1]["code"] == "final_answer_failed"
    assert result["steps"][0]["status"] == "failed"
    assert detail in str(stored)


@pytest.mark.parametrize("endpoint", ["get_research_job_api", "cancel_research_job_api", "get_research_session_api"])
def test_legacy_draft_text_is_quarantined_on_read(monkeypatch, endpoint):
    from app.api import routes_review
    from app.services.research_artifact_service import ResearchArtifactService
    from app.services.research_job_service import ResearchJobService
    from app.services.research_session_store import ResearchSessionStore

    stored = {
        "delivery_status": "draft", "draft_released": True, "status": "partial",
        "body": "Draft text", "answer": "Draft text",
        "references": ["file:///tmp/old/paper.pdf"], "research_state": {"review": "private"},
        "published_artifact_ref": "state://published-draft/1", "published_draft_version": 1,
    }
    monkeypatch.setattr(ResearchJobService, "get", lambda *_: {"result": stored})
    monkeypatch.setattr(ResearchJobService, "cancel", lambda *_: {"result": stored})
    monkeypatch.setattr(ResearchSessionStore, "get", lambda *_: {
        "status": "partial", "state": {"result_snapshot": stored},
    })
    monkeypatch.setattr(ResearchArtifactService, "read_published_delivery", lambda *a, **kw: None)

    public = getattr(routes_review, endpoint)("fixture", db=None).data["result"]
    assert public["status"] == "blocked"
    assert public["body"] == "" and public["references"] == []
    assert public["published_artifact_ref"] is None and not public["draft_released"]
    assert "research_state" not in public
    assert stored["references"] == ["file:///tmp/old/paper.pdf"]


def test_health_endpoint():
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["code"] == 0
    assert body["data"]["status"] == "healthy"


def test_openapi_schema_contains_core_routes():
    client = TestClient(app)

    response = client.get("/openapi.json")

    assert response.status_code == 200
    paths = response.json()["paths"]
    assert "/api/papers/search" in paths
    assert "/api/reviews/jobs" in paths
    assert "/api/library/search" in paths
    # 已废弃的同步入口不应再出现在 OpenAPI 中
    assert "/api/reviews/agent" not in paths
    assert "/api/reviews/generate" not in paths


def test_optional_api_key_protects_metrics_and_business_routes():
    settings = get_settings()
    previous = settings.app_api_key
    settings.app_api_key = "test-secret"
    try:
        client = TestClient(app)
        assert client.get("/health").status_code == 200
        assert client.get("/metrics").status_code == 401
        assert client.get(
            "/metrics", headers={"X-API-Key": "test-secret"}
        ).status_code == 200
        assert client.get("/api/reviews/sessions/missing").status_code == 401
    finally:
        settings.app_api_key = previous


def test_optional_api_key_protects_docs_redoc_and_openapi():
    """/docs /redoc /openapi.json 必须与 /metrics 一样遵循可选 API Key 保护。"""
    settings = get_settings()
    previous = settings.app_api_key
    settings.app_api_key = "test-secret"
    try:
        client = TestClient(app)
        assert client.get("/docs").status_code == 401
        assert client.get("/redoc").status_code == 401
        assert client.get("/openapi.json").status_code == 401
        assert client.get("/docs", headers={"X-API-Key": "test-secret"}).status_code == 200
        assert client.get("/redoc", headers={"X-API-Key": "test-secret"}).status_code == 200
        assert client.get("/openapi.json", headers={"X-API-Key": "test-secret"}).status_code == 200
    finally:
        settings.app_api_key = previous
