"""Pinned MinerU subprocess execution, local VLM lifecycle and durable diagnostics."""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import json
import os
import signal
import socket
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from rob import data
from rob.extraction.artifacts import save_json, sha256

MODEL_MANIFEST = Path(__file__).resolve().parents[2] / "config/mineru/models.json"


@dataclass(frozen=True)
class MineruConfig:
    executable: Path
    models: Path
    home: Path
    port: int = 0
    timeout: float = 3600
    startup_timeout: float = 600

    @classmethod
    def from_environment(cls, data_dir: Path) -> MineruConfig:
        root = data_dir / "mineru-runtime"
        return cls(
            Path(
                os.environ.get("ROB_MINERU_EXECUTABLE", str(root / ".venv/bin/mineru-kit"))
            ).resolve(),
            Path(os.environ.get("ROB_MINERU_MODELS", str(root / "models"))).resolve(),
            Path(os.environ.get("ROB_MINERU_HOME", str(root / "home"))).resolve(),
            int(os.environ.get("ROB_MINERU_PORT", "0")),
            float(os.environ.get("ROB_MINERU_TIMEOUT", "3600")),
        )

    def verify_models(self) -> dict[str, Any]:
        manifest: dict[str, Any] = json.loads(MODEL_MANIFEST.read_text())
        for name, expected in manifest["files"].items():
            path = self.models / name
            if not path.is_file() or sha256(path) != expected["sha256"]:
                raise ValueError(f"Model missing or modified: {name}")
        return manifest


def environment(config: MineruConfig, runtime: Path) -> dict[str, str]:
    env = {k: os.environ[k] for k in ("HOME", "USER", "LOGNAME", "TMPDIR") if k in os.environ}
    env.update(
        {
            "PATH": f"{config.executable.parent}:/usr/bin:/bin:/usr/sbin:/sbin",
            "MINERU_HOME": str(config.home),
            "MINERU_CONFIG": str(runtime),
            "MINERU_MODEL_SOURCE": "local",
            "MINERU_MODEL_SMALL_BACKEND": "onnx",
            "MINERU_MODEL_VLM_ENGINE": "llama-cpp",
            "MINERU_TABLE_DEVICE": "cpu",
            "MINERU_PROCESSING_WINDOW_SIZE": "2",
            "MINERU_INTRA_OP_NUM_THREADS": "4",
            "MINERU_INTER_OP_NUM_THREADS": "1",
            "MINERU_PDF_RENDER_THREADS": "1",
            "MINERU_LOG_LEVEL": "DEBUG",
            "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HOME": str(config.home / "cache/huggingface"),
            "XDG_CACHE_HOME": str(config.home / "cache"),
            "TORCH_HOME": str(config.home / "cache/torch"),
            "OMP_NUM_THREADS": "4",
            "OPENBLAS_NUM_THREADS": "4",
            "VECLIB_MAXIMUM_THREADS": "4",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    return env


def local_get(port: int, path: str) -> bytes:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"http://127.0.0.1:{port}/{path}", timeout=1) as response:
        return bytes(response.read())


async def stop(process: asyncio.subprocess.Process) -> None:
    # Signal the group even when its leader exited: the VLM has a native child.
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(process.wait(), 8)
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    await process.wait()


class MineruRunner:
    def __init__(self, config: MineruConfig) -> None:
        self.config = config
        self._models: dict[str, Any] | None = None

    async def run(self, pdf: Path, directory: Path) -> Path:
        cfg = self.config
        cfg.home.mkdir(parents=True, exist_ok=True)
        # A second app pointing at this runtime must never start another VLM slot.
        with (cfg.home / "execution.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return await self._run(pdf.resolve(), directory.resolve())

    async def _run(self, pdf: Path, directory: Path) -> Path:
        cfg = self.config
        directory.mkdir(parents=True, exist_ok=True)
        record: dict[str, Any] = {
            "started_at": data.now(),
            "status": "starting",
            "input_sha256": sha256(pdf),
            "python_host": sys.version,
            "timeout_seconds": cfg.timeout,
        }
        processes: list[asyncio.subprocess.Process] = []
        handles: list[BinaryIO] = []
        start = time.monotonic()
        env: dict[str, str] = {}

        async def launch(command: list[str], name: str) -> asyncio.subprocess.Process:
            handle = (directory / name).open("wb")
            handles.append(handle)
            process = await asyncio.create_subprocess_exec(
                *command,
                cwd=directory,
                env=env,
                stdout=handle,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,
            )
            processes.append(process)
            return process

        try:
            async with asyncio.timeout(cfg.timeout):
                if self._models is None:
                    self._models = await asyncio.to_thread(cfg.verify_models)
                record["model_revisions"] = self._models["revisions"]
                record["model_manifest_sha256"] = sha256(MODEL_MANIFEST)
                with socket.socket() as probe:
                    probe.bind(("127.0.0.1", cfg.port))
                    port = probe.getsockname()[1]
                runtime = directory / "runtime.json"
                save_json(
                    runtime,
                    {
                        "model": {
                            "source": "local",
                            "base_dir": str(cfg.models),
                            "small_backend": "onnx",
                            "vlm": {
                                "engine": "llama-cpp",
                                "server_url": f"http://127.0.0.1:{port}",
                                "max_concurrency": 1,
                                "http_timeout": 600,
                            },
                        },
                        "llm_aided": {
                            "features": {
                                "title_leveling": False,
                                "cross_page_table_cell_merge": False,
                            }
                        },
                    },
                )
                env = environment(cfg, runtime)
                save_json(directory / "environment.json", env)
                python = str(cfg.executable.parent / "python")
                check = await launch(
                    [
                        python,
                        "-c",
                        "import importlib.metadata as m,json; "
                        "from mineru.config import config; "
                        "assert m.version('mineru') == '4.0.10'; "
                        "assert m.version('docvortex') == '0.5.4'; "
                        "print(json.dumps({'packages':{d.metadata['Name']:d.version for d in "
                        "m.distributions()},'config':config.model_dump()},default=str,indent=2))",
                    ],
                    "effective-config.json",
                )
                if await check.wait() != 0:
                    raise RuntimeError("MinerU version/configuration check failed")
                archive = directory / "result.zip"
                cli = [
                    str(cfg.executable),
                    "parse",
                    str(pdf),
                    "--pages",
                    "all",
                    "--tier",
                    "standard",
                    "--ocr-mode",
                    "ocr",
                    "--disable-image-analysis",
                    "--format",
                    "zip",
                    "-o",
                    str(archive),
                ]
                server = [
                    str(cfg.executable),
                    "vlm-server",
                    "--engine",
                    "llama-cpp",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--parallel",
                    "1",
                    "--ctx-size",
                    "0",
                    "--threads",
                    "4",
                    "--threads-batch",
                    "4",
                    "--n-gpu-layers",
                    "99",
                    "--log-verbosity",
                    "4",
                    "--offline",
                ]
                save_json(directory / "commands.json", {"cli": cli, "server": server})
                process = await launch(server, "vlm-server.log")
                async with asyncio.timeout(cfg.startup_timeout):
                    while True:
                        if process.returncode is not None:
                            raise RuntimeError("Local VLM exited before becoming ready")
                        try:
                            await asyncio.to_thread(local_get, port, "health")
                            break
                        except (OSError, urllib.error.URLError):
                            await asyncio.sleep(0.5)
                (directory / "vlm-props.json").write_bytes(
                    await asyncio.to_thread(local_get, port, "props")
                )
                parser = await launch(cli, "parse.log")
                code = await parser.wait()
                record["exit_code"] = code
                if code:
                    raise RuntimeError(f"MinerU exited with code {code}; see parse.log")
                if sha256(pdf) != record["input_sha256"]:
                    raise ValueError("Input changed during extraction")
                record["status"] = "completed"
                return archive
        except BaseException as exc:
            record["status"] = (
                "timeout"
                if isinstance(exc, TimeoutError)
                else "interrupted"
                if isinstance(exc, asyncio.CancelledError)
                else "failed"
            )
            record["error"] = repr(exc)
            raise
        finally:
            for process in reversed(processes):
                await stop(process)
            for handle in handles:
                handle.close()
            record.update(finished_at=data.now(), elapsed_seconds=time.monotonic() - start)
            save_json(directory / "execution.json", record)
