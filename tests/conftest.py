"""pytest 共享 fixtures。"""

from __future__ import annotations

import os
import sys

# 确保项目根目录在 sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# 测试运行同一条 hybrid 业务路径，模型使用确定性替身；数据库集成单独显式启用。
os.environ.setdefault("RETRIEVAL_RANKING_MODE", "hybrid")
os.environ["CARD_CHUNK_RETRIEVAL_MODE"] = "hybrid"
os.environ["CARD_VECTOR_DB_FAILURE_POLICY"] = "fail"
os.environ["CARD_VECTOR_BACKEND"] = "numpy"

# 把测试期间的文件日志隔离到 logs/test/：很多用例直接调用 run_research_agent
# 等函数，会真实打印"Agent started/step"等运行痕迹；若写入生产 logs/app.log，
# 排查真实任务时会混入"幽灵执行"。必须在 app.core.logger 被首次导入前设置。
os.environ.setdefault("APP_LOG_DIR", os.path.join("logs", "test"))

import pytest


@pytest.fixture(autouse=True)
def standalone_test_runtime(request, monkeypatch, tmp_path):
    import json
    from pathlib import Path

    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from app.agent import react_context
    from app.database.models import Base
    from app.services import durable_execution_service
    manifest = json.loads((Path(__file__).parent / 'reference_v1/manifest.json').read_text(encoding='utf-8'))
    historical = request.path.name in manifest['test_modules']
    if historical or request.path.name == 'test_legacy_checkpoint_migration.py':
        from tests.reference_v1.subagent_loop import record_subagent_observation
        original = react_context.record_tool_observation
        def observe(state, payload):
            if state.get('active_subagent'):
                return record_subagent_observation(state, payload)
            return original(state, payload)
        monkeypatch.setattr(react_context, 'record_tool_observation', observe)
    # WHY: 直接Python入口使用临时库；不让测试初始化或写入开发者的真实研究库。
    engines = []
    def session():
        if not engines:
            engine = create_engine('sqlite:///' + str(tmp_path / 'standalone.db'), connect_args={'check_same_thread': False})
            Base.metadata.create_all(engine)
            engines.append(engine)
        return sessionmaker(bind=engines[0])()
    monkeypatch.setattr(durable_execution_service, 'standalone_session', session)
    yield
    for engine in engines:
        engine.dispose()


@pytest.fixture
def legacy_pipeline(monkeypatch):
    from contextlib import nullcontext

    from app.agent import graph
    from app.services import durable_execution_service
    from tests.reference_v1.pipeline import run_pipeline

    monkeypatch.setattr(durable_execution_service, "standalone_execution_scope", lambda state: nullcontext(None))
    monkeypatch.setattr(graph, "_run_autonomous_pipeline", run_pipeline)


@pytest.fixture(autouse=True)
def forbid_provider_connections(monkeypatch):
    if os.environ.get("RRA_OFFLINE_TESTS") != "1":
        return
    import socket
    from ipaddress import ip_address

    def guard(connect):
        def connect_local(sock, address):
            if sock.family == getattr(socket, "AF_UNIX", None):
                return connect(sock, address)
            try:
                local = ip_address(address[0]).is_loopback
            except (TypeError, ValueError):
                local = False
            # WHY: Windows 的 asyncio 使用 loopback 建立进程内自唤醒通道。
            if local:
                return connect(sock, address)
            pytest.fail("CI tests must mock outbound connections")
        return connect_local

    monkeypatch.setattr(socket.socket, "connect", guard(socket.socket.connect))
    monkeypatch.setattr(socket.socket, "connect_ex", guard(socket.socket.connect_ex))


@pytest.fixture(autouse=True)
def offline_rag_models(monkeypatch, tmp_path):
    from app.agent import graph
    from app.core.config import get_settings
    from app.services import retrieval_ranking_service
    from app.tools import chunk_retriever
    from tests.retrieval_fakes import OfflineEmbedding, OfflineReranker

    settings = get_settings()
    monkeypatch.setattr(settings,"execution_report_enabled",False)
    monkeypatch.setattr(settings, "retrieval_cache_dir", str(tmp_path / "retrieval"))
    monkeypatch.setattr(settings, "dashscope_api_key", "offline-test")
    monkeypatch.setattr(settings, "retrieval_embedding_url", "https://example.invalid/embedding")
    monkeypatch.setattr(settings, "retrieval_rerank_url", "https://example.invalid/rerank")
    for module in (retrieval_ranking_service, chunk_retriever):
        monkeypatch.setattr(module, "EmbeddingClient", OfflineEmbedding)
        monkeypatch.setattr(module, "RerankerClient", OfflineReranker)
    # WHY: 本 fixture 只隔离环境检查；启动依赖检查本身由专用用例调用真实实现。
    monkeypatch.setattr(graph, "require_rag_runtime", lambda settings: {"ready": True})


@pytest.fixture
def sample_paper():
    """返回一个示例论文字典。"""
    return {
        "paper_id": "test:1",
        "title": "Vision Transformer for Image Classification",
        "authors": ["Alice", "Bob"],
        "year": 2023,
        "venue": "CVPR",
        "abstract": "This paper proposes a vision transformer.",
        "doi": "10.1000/test",
        "arxiv_id": None,
        "url": "https://example.com",
        "pdf_url": None,
        "citation_count": 50,
        "source": "test",
    }


@pytest.fixture
def sample_card():
    """返回一个示例 PaperCard 字典。"""
    return {
        "paper_id": "test:1",
        "title": "Vision Transformer for Image Classification",
        "year": 2023,
        "venue": "CVPR",
        "research_problem": "Improve image classification",
        "method": "Vision Transformer with self-attention",
        "dataset": "ImageNet",
        "metrics": ["Top-1 Accuracy"],
        "results": "85% accuracy",
        "contributions": ["New attention mechanism"],
        "limitations": ["Computationally expensive"],
        "relevance_reason": "Highly relevant to vision transformers",
        "evidence_source": "abstract",
    }


@pytest.fixture
def retry_clock(monkeypatch):
    """Advance both retry sleeps and cooldown clocks without real network waits."""
    import time
    from types import SimpleNamespace
    clock = SimpleNamespace(now=time.monotonic(), waits=[])
    def sleep(seconds):
        clock.waits.append(seconds)
        clock.now += seconds + 0.000001
    monkeypatch.setattr(time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(time, "sleep", sleep)
    return clock


@pytest.fixture
def db(tmp_path):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session

    from app.database.models import Base
    engine = create_engine("sqlite:///" + str(tmp_path / "v2.db"), connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        yield db
    engine.dispose()


@pytest.fixture
def agent_artifacts():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session

    from app.database.models import Base
    from app.services.research_artifact_service import ResearchArtifactService
    from app.services.research_execution_service import _STORE
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        service = ResearchArtifactService(db)
        token = _STORE.set(service)
        try:
            yield service
        finally:
            _STORE.reset(token)
    engine.dispose()

@pytest.fixture
def store(agent_artifacts):
    return agent_artifacts


@pytest.fixture
def observe_calls():
    observers = {}
    previous = sys.getprofile()

    def dispatch(frame, event, arg):
        if event == "call" and frame.f_code in observers:
            observers[frame.f_code](frame.f_locals.copy())
        if previous is not None:
            previous(frame, event, arg)

    def observe(fn, callback):
        from inspect import unwrap
        observers[unwrap(fn).__code__] = callback
        sys.setprofile(dispatch)

    try:
        yield observe
    finally:
        sys.setprofile(previous)
