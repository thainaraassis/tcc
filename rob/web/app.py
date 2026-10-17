"""The web application: creation, lifespan and shared state.

Runs on localhost, one person at a time. The token in the URL is
the only credential there is.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from rob import data
from rob.data import Database
from rob.extraction.artifacts import ADAPTER_VERSION, EXTRACTOR
from rob.storage import PdfStore

WEB_DIR: Final = Path(__file__).parent
TEMPLATES_DIR: Final = WEB_DIR / "templates"
STATIC_DIR: Final = WEB_DIR / "static"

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
        )


class Context:
    """What every request needs: the database, the file store and the settings."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.database: Database = data.open_database(settings.database_path)
        self.store = PdfStore(settings.pdf_dir)

    def close(self) -> None:
        self.database.close()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the application. Importing this module must not touch the disk."""
    resolved = settings or Settings.from_environment()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        context = Context(resolved)
        from rob.extraction.mineru import MineruConfig, MineruRunner
        from rob.extraction.worker import acquire_worker_lock, consume

        lock = None
        worker = None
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
        try:
            yield
        finally:
            if worker:
                worker.cancel()
                with suppress(asyncio.CancelledError):
                    await worker
            if lock:
                lock.close()
            context.close()

    app = FastAPI(title="Avaliação de risco de viés", lifespan=lifespan, docs_url=None)
    app.state.templates = Jinja2Templates(directory=TEMPLATES_DIR)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    from rob.web.routes import router

    app.include_router(router)
    return app
