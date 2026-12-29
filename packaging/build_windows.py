"""Build the standalone Windows bundle with PyInstaller (and optionally Inno Setup)."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGING = ROOT / "packaging"
DIST = ROOT / "dist"
BUILD = ROOT / "build"


def run_step(command: list[str], log_path: Path, env: dict[str, str]) -> None:
    print(f"Running: {' '.join(command)}", flush=True)
    started = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log_file:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=log_file, stderr=subprocess.STDOUT)
    elapsed = time.monotonic() - started
    print(f"Finished {log_path.name} (exit={result.returncode}, {elapsed:.1f}s)", flush=True)
    if result.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-8000:]
        print(tail, flush=True)
        raise SystemExit(result.returncode)


def main() -> int:
    DIST.mkdir(parents=True, exist_ok=True)
    BUILD.mkdir(parents=True, exist_ok=True)
    logs = BUILD / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

    run_step(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--distpath",
            str(PACKAGING / "dist"),
            "--workpath",
            str(BUILD / "pyinstaller"),
            str(PACKAGING / "bridge_oma.spec"),
        ],
        logs / "pyinstaller.log",
        env,
    )

    iscc = shutil.which("ISCC") or shutil.which("ISCC.exe")
    if iscc:
        run_step([iscc, f"/O{DIST}", str(PACKAGING / "installer.iss")], logs / "inno.log", env)
    else:
        print("Inno Setup compiler (ISCC) not found on PATH; skipping installer packaging.")

    checksums = {}
    for artifact in sorted(DIST.glob("*.exe")):
        checksums[artifact.name] = {
            "bytes": artifact.stat().st_size,
            "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        }
    if checksums:
        (DIST / "checksums.json").write_text(json.dumps(checksums, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
