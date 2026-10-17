"""Prepare an independent, pinned runtime.

Default: install the hash-locked packages with uv. --copy-packages is an explicit
same-platform offline fallback; installed versions are recorded, not checked against the lock.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from rob.extraction.artifacts import save_json, sha256
from rob.extraction.mineru import MineruConfig

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--models-from", type=Path, required=True)
    parser.add_argument(
        "--copy-packages",
        type=Path,
        help="Explicit offline fallback: source .venv (Python 3.12, same OS/arch)",
    )
    args = parser.parse_args()
    target = args.destination.resolve()
    target.mkdir(parents=True, exist_ok=False)
    python = target / ".venv/bin/python"
    subprocess.run(["uv", "venv", "--python", "3.12", str(target / ".venv")], check=True)
    if args.copy_packages:
        source = args.copy_packages.resolve() / "lib/python3.12/site-packages"
        shutil.copytree(source, target / ".venv/lib/python3.12/site-packages", dirs_exist_ok=True)
        # Recreate the only entry point used; multiprocessing requires this guard.
        executable = target / ".venv/bin/mineru-kit"
        executable.write_text(
            f"#!{python}\nfrom mineru.kit.main import main\n"
            'if __name__ == "__main__":\n    main()\n'
        )
        executable.chmod(0o755)
    else:
        subprocess.run(
            [
                "uv",
                "pip",
                "sync",
                "--python",
                str(python),
                "--require-hashes",
                str(ROOT / "config/mineru/requirements.lock.txt"),
            ],
            check=True,
        )
    shutil.copytree(args.models_from.resolve(), target / "models")
    config = MineruConfig(target / ".venv/bin/mineru-kit", target / "models", target / "home")
    config.verify_models()
    versions = subprocess.check_output(
        [
            str(python),
            "-c",
            "import importlib.metadata as m,json; print(json.dumps({d.metadata['Name'].lower():"
            "d.version for d in m.distributions()}))",
        ],
        text=True,
    )
    packages = json.loads(versions)
    save_json(
        target / "preparation.json",
        {
            "mode": "copied_installed_packages" if args.copy_packages else "hash_locked_install",
            "packages": packages,
            "models_manifest_sha256": sha256(ROOT / "config/mineru/models.json"),
        },
    )
    print(target)


if __name__ == "__main__":
    main()
