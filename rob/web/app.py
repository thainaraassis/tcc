"""The web application: creation, lifespan and shared state.

Runs on localhost, one person at a time. The token in the URL is
the only credential there is.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from rob import data
from rob.data import Database
from rob.storage import PdfStore

WEB_DIR: Final = Path(__file__).parent
TEMPLATES_DIR: Final = WEB_DIR / "templates"
STATIC_DIR: Final = WEB_DIR / "static"

# Until extraction exists, documents come from markdown already on disk.
DEFAULT_EXTRACTOR: Final = "markdown"
DEFAULT_EXTRACTOR_VERSION: Final = "1"


@dataclass(frozen=True, slots=True)
class Settings:
    """Where things live. One object so tests can point it at a temp dir."""

    data_dir: Path
    extractor: str = DEFAULT_EXTRACTOR
    extractor_version: str = DEFAULT_EXTRACTOR_VERSION
    provider: str = "OpenRouter"
    model: str = "[modelo a definir]"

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
        return cls(data_dir=Path(os.environ.get("ROB_DATA_DIR", "data")))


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
        # A task left `running` by a crash would otherwise sit there forever:
        # the queue is durable but the process is not.
        data.requeue_stale_running_tasks(context.database)
        app.state.context = context
        try:
            yield
        finally:
            context.close()

    app = FastAPI(title="Avaliação de risco de viés", lifespan=lifespan, docs_url=None)
    app.state.templates = Jinja2Templates(directory=TEMPLATES_DIR)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    from rob.web.routes import router

    app.include_router(router)
    return app
