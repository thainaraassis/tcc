"""The web application: creation, lifespan and shared state.

Runs on localhost, one person at a time. The token in the URL is
the only credential there is.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from rob import data
from rob.data import Database
from rob.extraction.artifacts import ADAPTER_VERSION, EXTRACTOR
from rob.judgement.config import PromptConfig
from rob.model.cache import CacheStore
from rob.model.client import ModelClient, OpenRouterClient
from rob.storage import PdfStore

# The React interface, built with `npm run build` inside frontend/.
FRONTEND_DIR: Final = Path(__file__).resolve().parents[2] / "frontend" / "dist"

# MinerU is the default extraction backend.
DEFAULT_EXTRACTOR: Final = EXTRACTOR
DEFAULT_EXTRACTOR_VERSION: Final = ADAPTER_VERSION


@dataclass(frozen=True, slots=True)
class Settings:
    """Where things live. One object so tests can point it at a temp dir."""

    data_dir: Path
    extractor: str = DEFAULT_EXTRACTOR
    extractor_version: str = DEFAULT_EXTRACTOR_VERSION
    extraction_enabled: bool = True
    provider: str = "OpenRouter"
    model: str = "[modelo a definir]"
    openrouter_api_key: str = field(default="", repr=False)
    prompt_config: PromptConfig = field(default_factory=PromptConfig.for_model)
    frontend_dir: Path = FRONTEND_DIR

    def __post_init__(self) -> None:
        if self.extraction_enabled and (self.extractor, self.extractor_version) != (
            EXTRACTOR,
            ADAPTER_VERSION,
        ):
            raise ValueError("A extração ativa exige o extrator MinerU e a versão compatível.")

    @property
    def database_path(self) -> Path:
        return self.data_dir / "app.sqlite3"

    @property
    def pdf_dir(self) -> Path:
        return self.data_dir / "pdfs"

    @property
    def backup_dir(self) -> Path:
        return self.data_dir / "backup"

    @classmethod
    def from_environment(cls) -> Settings:
        mode = os.environ.get("ROB_EXTRACTION", "mineru")
        if mode not in {"mineru", "disabled"}:
            raise ValueError("ROB_EXTRACTION deve ser mineru ou disabled.")
        enabled = mode == "mineru"
        return cls(
            data_dir=Path(os.environ.get("ROB_DATA_DIR", "data")).resolve(),
            extraction_enabled=enabled,
            openrouter_api_key=os.environ.get("OPENROUTER_API_KEY", "").strip(),
            prompt_config=PromptConfig.from_environment(),
        )


class Context:
    """What every request needs: the database, the file store and the settings."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.database: Database = data.open_database(settings.database_path)
        self.store = PdfStore(settings.pdf_dir)

    def close(self) -> None:
        self.database.close()


def create_app(
    settings: Settings | None = None, *, model_client: ModelClient | None = None
) -> FastAPI:
    """Build the application. Importing this module must not touch the disk."""
    resolved = settings or Settings.from_environment()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        context = Context(resolved)
        from rob.extraction.mineru import MineruConfig, MineruRunner
        from rob.extraction.worker import acquire_worker_lock, consume

        lock = None
        worker = None
        judgement_lock = None
        judgement_worker = None
        dispatcher = None
        cache = None
        live_client = None
        if resolved.extraction_enabled:
            lock = acquire_worker_lock(resolved.data_dir / "extractions")
        # A task left `running` by a crash would otherwise sit there forever:
        # the queue is durable but the process is not.
        if resolved.extraction_enabled:
            with context.database.write() as connection:
                connection.execute(
                    "UPDATE task SET state='pending',started_at=NULL "
                    "WHERE state='running' AND id IN (SELECT task_id FROM extraction_job)"
                )
            worker = asyncio.create_task(
                consume(
                    context.database,
                    context.store,
                    resolved.data_dir / "extractions",
                    MineruRunner(MineruConfig.from_environment(resolved.data_dir)),
                )
            )
        app.state.context = context
        app.state.judgement_enabled = bool(resolved.openrouter_api_key or model_client)
        try:
            if app.state.judgement_enabled:
                from rob.judgement.service import JudgementService, recover

                judgement_lock = acquire_worker_lock(resolved.data_dir / "judgements")
                cache = CacheStore(resolved.data_dir / "cache.sqlite3")
                if model_client is None:
                    live_client = OpenRouterClient(
                        resolved.openrouter_api_key,
                        prices={resolved.prompt_config.model: resolved.prompt_config.price},
                    )
                client = model_client or live_client
                assert client is not None
                recover(context.database)
                judgement_worker = asyncio.create_task(
                    JudgementService(context.database, client, cache).consume()
                )
                from rob.web.dispatch import consume as dispatch

                dispatcher = asyncio.create_task(dispatch(context.database, resolved.prompt_config))
            yield
        finally:
            if dispatcher:
                dispatcher.cancel()
                with suppress(asyncio.CancelledError):
                    await dispatcher
            if judgement_worker:
                judgement_worker.cancel()
                with suppress(asyncio.CancelledError):
                    await judgement_worker
            if live_client:
                await live_client.close()
            if cache:
                cache.close()
            if judgement_lock:
                judgement_lock.close()
            if worker:
                worker.cancel()
                with suppress(asyncio.CancelledError):
                    await worker
            if lock:
                lock.close()
            context.close()

    app = FastAPI(title="Avaliação de risco de viés", lifespan=lifespan, docs_url=None)

    from rob.web.api import router

    app.include_router(router)
    _serve_interface(app, resolved.frontend_dir)
    return app


def _serve_interface(app: FastAPI, directory: Path) -> None:
    """Hand the built React interface to the browser; it does its own routing."""
    if (directory / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=directory / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    async def interface(path: str) -> FileResponse:
        if path.startswith("api/"):
            raise HTTPException(404, "Endereço não encontrado.")
        file = (directory / path).resolve()
        if path and file.is_file() and file.is_relative_to(directory.resolve()):
            return FileResponse(file)
        index = directory / "index.html"
        if not index.is_file():
            raise HTTPException(503, "A interface ainda não foi gerada. Rode npm run build.")
        # Never from the browser's cache: it names the files of the current build.
        return FileResponse(index, headers={"Cache-Control": "no-cache"})
