"""Stage just the submitted provider and registration on the leaderboard's exact revision."""

import io
import json
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCES = json.loads((ROOT / "manifests/references.json").read_text())
SCORER = REFERENCES["extractbench"]["commit"]
PIPELINE = "docextract_qwen3_8_27b_fp8"
REGISTRY = "src/extract_bench/inference/providers/extract/__init__.py"
PIPELINES = "src/extract_bench/inference/pipelines/extract.py"
PROVIDER = "src/extract_bench/inference/providers/extract/docextract.py"


def git(repo: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=repo)


def stage_runner(bench: Path, destination: Path, revision: str) -> None:
    """Apply the two registration hunks. Runner, timing, dataset loader and scorer stay upstream."""
    destination.mkdir(parents=True, exist_ok=False)
    source = git(bench, "archive", SCORER, "src")
    with tarfile.open(fileobj=io.BytesIO(source)) as archive:
        archive.extractall(destination, filter="data")
    # Current main also registers an install extra. The pinned registry predates extras.
    registry = destination / REGISTRY
    modules = registry.read_text()
    marker = '    "deepseek_oneshot_extract",'
    if modules.count(marker) != 1:
        raise ValueError("Unexpected provider registry")
    registry.write_text(modules.replace(marker, marker + '\n    "docextract",'))
    # Only the pipeline addition relative to its upstream base is needed on the old revision.
    base = REFERENCES["extractbench"]["provider_base"]
    patch = git(bench, "diff", "-U1", base, revision, "--", PIPELINES)
    if PIPELINE.encode() not in patch:
        raise ValueError("Missing pipeline registration")
    subprocess.run(["patch", "-p1", "-F0", "--batch"], input=patch, cwd=destination, check=True)
    (destination / PROVIDER).write_bytes(git(bench, "show", f"{revision}:{PROVIDER}"))
