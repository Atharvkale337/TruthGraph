from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session, sessionmaker

from truthgraph.config import Settings, get_settings
from truthgraph.connectors.base import SourceConnector
from truthgraph.connectors.github_docs import GitHubDocsConnector
from truthgraph.connectors.wikipedia import WikipediaConnector
from truthgraph.db.models import Source
from truthgraph.db.session import get_session_factory
from truthgraph.llm.client import GeminiLLMClient, LLMClient, OllamaLLMClient, OpenAILLMClient
from truthgraph.ml.embeddings import BGEEmbeddingProvider, EmbeddingProvider
from truthgraph.ml.nli import DebertaNLIVerifier, NLIVerifier

DEFAULT_BENCHMARK_RESULTS_PATH = (
    Path(__file__).resolve().parents[3] / "evals" / "results" / "latest.json"
)
ALLOWED_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)


def build_default_llm_client(settings: Settings | None = None) -> LLMClient:
    """Construct the configured LLMClient lazily without logging secrets."""
    cfg = settings or get_settings()
    provider = cfg.llm_provider.strip().lower()
    if provider == "gemini":
        if not cfg.gemini_api_key:
            raise RuntimeError("LLM_PROVIDER=gemini requires GEMINI_API_KEY to be set.")
        return GeminiLLMClient(api_key=cfg.gemini_api_key)
    if provider == "openai":
        if not cfg.openai_api_key:
            raise RuntimeError("LLM_PROVIDER=openai requires OPENAI_API_KEY to be set.")
        return OpenAILLMClient(api_key=cfg.openai_api_key)
    if provider == "ollama":
        return OllamaLLMClient(base_url=cfg.ollama_base_url)
    raise RuntimeError(
        f"Unsupported LLM_PROVIDER={cfg.llm_provider!r} (expected gemini, openai, or ollama)."
    )


def build_default_embedder(settings: Settings | None = None) -> EmbeddingProvider:
    """Construct the configured local embedding provider lazily."""
    cfg = settings or get_settings()
    return BGEEmbeddingProvider(cfg.embedding_model_name)


def build_default_verifier(settings: Settings | None = None) -> NLIVerifier:
    """Construct the configured local DeBERTa NLI verifier lazily."""
    cfg = settings or get_settings()
    return DebertaNLIVerifier(cfg.nli_model_name)


def build_default_connector(source: Source, settings: Settings | None = None) -> SourceConnector:
    """Construct a SourceConnector for a registered Source."""
    if source.connector_type == "wikipedia":
        return WikipediaConnector(
            page_title=source.external_key,
            external_key=source.external_key,
        )
    if source.connector_type != "github_docs":
        raise ValueError(f"Unsupported connector_type: {source.connector_type!r}")
    cfg = settings or get_settings()
    config = source.config_json or {}
    raw_docs_path = config.get("docs_path")
    docs_path = "docs" if raw_docs_path is None else str(raw_docs_path)
    return GitHubDocsConnector(
        repo=source.external_key,
        docs_path=docs_path,
        external_key=source.external_key,
        token=cfg.github_token,
    )


@dataclass(slots=True)
class AppDependencies:
    """Injectable runtime dependencies scoped to a single FastAPI app instance."""

    session_factory: sessionmaker[Session] | None = None
    llm_client: LLMClient | None = None
    embedder: EmbeddingProvider | None = None
    verifier: NLIVerifier | None = None
    connector_factory: Callable[[Source], SourceConnector] | None = None
    benchmark_results_path: Path = field(
        default_factory=lambda: DEFAULT_BENCHMARK_RESULTS_PATH
    )
    _lock: threading.Lock = field(
        default_factory=threading.Lock,
        init=False,
        repr=False,
        compare=False,
    )

    def resolve_session_factory(self) -> sessionmaker[Session]:
        if self.session_factory is None:
            with self._lock:
                if self.session_factory is None:
                    self.session_factory = get_session_factory()
        return self.session_factory

    def resolve_llm(self) -> LLMClient:
        if self.llm_client is None:
            with self._lock:
                if self.llm_client is None:
                    self.llm_client = build_default_llm_client()
        return self.llm_client

    def resolve_embedder(self) -> EmbeddingProvider:
        if self.embedder is None:
            with self._lock:
                if self.embedder is None:
                    self.embedder = build_default_embedder()
        return self.embedder

    def resolve_verifier(self) -> NLIVerifier:
        if self.verifier is None:
            with self._lock:
                if self.verifier is None:
                    self.verifier = build_default_verifier()
        return self.verifier

    def resolve_connector(self, source: Source) -> SourceConnector:
        if self.connector_factory is not None:
            return self.connector_factory(source)
        return build_default_connector(source)


def create_app(
    *,
    session_factory: sessionmaker[Session] | None = None,
    llm_client: LLMClient | None = None,
    embedder: EmbeddingProvider | None = None,
    verifier: NLIVerifier | None = None,
    connector_factory: Callable[[Source], SourceConnector] | None = None,
    benchmark_results_path: Path | None = None,
) -> FastAPI:
    """Create a FastAPI app with isolated dependency injection and local Vite CORS."""
    from truthgraph.api.routes import router

    fast_app = FastAPI(
        title="TRUTHGRAPH API",
        version="0.1.0",
        description=(
            "Continuous claim verification, change-impact, and provenance API "
            "over versioned public documentation."
        ),
    )
    fast_app.add_middleware(
        CORSMiddleware,
        allow_origins=list(ALLOWED_CORS_ORIGINS),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    fast_app.state.deps = AppDependencies(
        session_factory=session_factory,
        llm_client=llm_client,
        embedder=embedder,
        verifier=verifier,
        connector_factory=connector_factory,
        benchmark_results_path=(
            benchmark_results_path
            if benchmark_results_path is not None
            else DEFAULT_BENCHMARK_RESULTS_PATH
        ),
    )
    fast_app.include_router(router)
    return fast_app


app = create_app()
