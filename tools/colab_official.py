"""Supervise an isolated ExtractBench job on one Colab G4. Use --prepare-only before allocating."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import signal
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

from colab_probe import (
    GPU_SAMPLE,
    REMOTE,
    colab,
    colab_env,
    interrupt,
    job_code,
    remote,
    unpack_code,
)
from official_runner import PROVIDER, REFERENCES, ROOT, SCORER, git, stage_runner

ARTIFACTS = ROOT / "artifacts/official"
OUT = "/content/official"
ESTIMATED_RATE = 8.9


def bundle(bench: Path, archive: Path) -> dict:
    """Archive committed source only. No model cache, data, .env or previous inference outputs."""
    source = git(ROOT, "rev-parse", "HEAD").decode().strip()
    provider = git(bench, "rev-parse", "HEAD").decode().strip()
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        tracked = git(
            ROOT,
            "archive",
            source,
            "src",
            "runtimes",
            "manifests/colab/full-27b-last.json",
            "manifests/model-research.json",
            "manifests/references.json",
        )
        with tarfile.open(fileobj=io.BytesIO(tracked)) as files:
            files.extractall(root, filter="data")
        (root / "SOURCE_COMMIT").write_text(source)
        stage_runner(bench, root / "benchmark", provider)
        if f'SERVER_REVISION = "{source}"' not in (root / "benchmark" / PROVIDER).read_text():
            raise ValueError("The provider does not pin the current docextract commit")
        with tarfile.open(archive, "w:gz") as files:
            for path in sorted(root.iterdir()):
                files.add(path, arcname=path.name)
    return {
        "docextract": source,
        "provider": provider,
        "scorer": SCORER,
        "dataset": REFERENCES["dataset"]["revision"],
        "bundle_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
    }


def usage():
    report = colab("usage", capture=True, timeout=35)
    fields = [
        re.search(key + r": ([\d.]+)", report)
        for key in ("Current balance", "Usage rate", "Active assignments")
    ]
    if not all(fields):
        raise RuntimeError("Could not verify Colab usage")
    return tuple(float(match[1]) for match in fields)


def command(mode):
    return f"""
set -u
export PYTHONPATH={REMOTE}/benchmark/src:{REMOTE}/src
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu={GPU_SAMPLE} --format=csv -l 30 > {OUT}/gpu.csv 2>&1 &
sampler=$!
snapshot() {{
    tar -czf /content/checkpoint.tmp -C {OUT} . && mv /content/checkpoint.tmp /content/checkpoint.tar.gz
}}
(while sleep 120; do snapshot; done) &
backup=$!
(
    set -e
    echo '== setup'; date -u
    pip install -q uv
    uv pip install --system -q -r runtimes/colab/requirements.txt
    echo '== worker'; date -u
    python -u -m runtimes.colab.official {mode} --out {OUT}
)
code=$?
kill "$backup" "$sampler" 2>/dev/null || true
wait "$backup" "$sampler" 2>/dev/null || true
echo "== finalizing $code"
snapshot || exit 4
echo "== exit $code"
"""


def download(session, name, destination, timeout):
    partial = destination.with_suffix(".part")
    partial.unlink(missing_ok=True)
    try:
        colab("download", "-s", session, name, str(partial), capture=True, timeout=timeout)
        if not partial.exists():
            return False
        if name.endswith(".tar.gz"):
            with tarfile.open(partial) as files:
                files.extractall(destination.parent / "files", filter="data")
        partial.replace(destination)
        return True
    except (subprocess.CalledProcessError, tarfile.TarError, EOFError, OSError):
        return False


def checkpoint(session, local):
    if not download(session, "/content/checkpoint.tar.gz", local / "checkpoint.tar.gz", 100):
        return False
    results = sorted((local / "files/output").rglob("*.result.json"))
    print(f"Copied {len(results)} result files", flush=True)
    return True


def follow(session, local, deadline):
    log = local / "run.log"
    next_copy = time.monotonic() + 135
    last_contact = time.monotonic()
    while time.monotonic() < deadline - 135:
        time.sleep(30)
        if download(session, OUT + "/run.log", log, 45):
            last_contact = time.monotonic()
            lines = log.read_text(errors="replace").replace("\r", "\n").splitlines()
            ended = next((line for line in reversed(lines) if line.startswith("== exit ")), None)
            print(
                f"{(deadline - time.monotonic()) / 60:.1f} min remaining, {len(lines)} log lines", flush=True
            )
            if ended:
                if not checkpoint(session, local) and not checkpoint(session, local):
                    raise RuntimeError("Final checkpoint could not be downloaded")
                return int(ended.split()[-1])
        if time.monotonic() - last_contact > 300:
            raise RuntimeError("Lost contact with the Colab VM")
        if time.monotonic() >= next_copy:
            checkpoint(session, local)
            next_copy = time.monotonic() + 120
    checkpoint(session, local)
    raise RuntimeError("Stopped at the session deadline")


def launch(session, local, info, cap, mode):
    balance, _, active = usage()
    if active or balance < cap:
        raise RuntimeError("Need an idle account and sufficient Colab balance")
    started = time.monotonic()
    holder = None
    try:
        colab("new", "-s", session, "--gpu", "G4", capture=True, timeout=240)
        _, rate, active = usage()
        if active != 1 or rate <= 0:
            raise RuntimeError("Could not verify a single active G4 and its rate")
        # Reserve time for the CLI to release the VM even if a large transfer stalls.
        seconds = math.floor(cap * 3600 / rate)
        deadline = started + seconds - 150
        info.update(balance_before=balance, rate=rate, cap=cap, session=session)
        (local / "session.json").write_text(json.dumps(info, indent=2))
        print(f"G4 rate {rate:.2f} units/h, cap {cap:.2f}, including setup and shutdown", flush=True)
        if deadline - time.monotonic() < 420:
            raise RuntimeError("Insufficient time for setup")
        signal.signal(signal.SIGALRM, interrupt)
        signal.alarm(int(deadline - time.monotonic()))
        colab(
            "upload",
            "-s",
            session,
            str(local / "source.tar.gz"),
            "/content/source.tar.gz",
            capture=True,
            timeout=120,
        )
        # Independent of the laptop connection. The VM unassigns itself near the deadline.
        seconds_left = int(deadline - time.monotonic())
        remote(
            session,
            f"""
from google.colab import runtime
import threading
release_timer = threading.Timer({seconds_left}, runtime.unassign)
release_timer.daemon = True
release_timer.start()
"""
            + unpack_code(OUT),
        )
        holder = subprocess.Popen(
            ["colab", "exec", "-s", session, "--timeout", str(seconds_left)],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
            env=colab_env(),
        )
        holder.stdin.write(job_code(command(mode), OUT))
        holder.stdin.close()
        return follow(session, local, deadline)
    finally:
        signal.alarm(0)
        if holder and holder.poll() is None:
            holder.kill()
            holder.wait()
        for _ in range(3):
            colab("stop", "-s", session, capture=True, check=False, timeout=35)
            sessions = colab("sessions", capture=True, timeout=25)
            after, _, active = usage()
            if session not in sessions and not active:
                info.update(
                    balance_after=after,
                    spent=round(balance - after, 3),
                    elapsed_seconds=round(time.monotonic() - started, 1),
                    released=True,
                )
                (local / "session.json").write_text(json.dumps(info, indent=2))
                print(f"No active assignments. Balance {after:.2f}, change {balance - after:.2f}", flush=True)
                break
        else:
            raise RuntimeError(f"Check release of {session} with colab sessions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["pilot", "full"])
    parser.add_argument("--bench", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--cap", type=float)
    args = parser.parse_args()
    if not args.prepare_only and not (0 < (args.cap or 0) <= (15 if args.mode == "pilot" else 85)):
        parser.error("Specify the remaining authorized session budget with --cap")
    mode = args.mode
    name = ("prepare-" if args.prepare_only else "") + mode + time.strftime("-%Y%m%d-%H%M%S")
    local = ARTIFACTS / name
    local.mkdir(parents=True, exist_ok=False)
    info = bundle(args.bench.resolve(), local / "source.tar.gz")
    (local / "session.json").write_text(json.dumps(info, indent=2))
    print(f"Prepared {local}", flush=True)
    if args.prepare_only:
        return
    print(f"G4, up to {args.cap / ESTIMATED_RATE:.2f} hours at {ESTIMATED_RATE} units/h", flush=True)
    signal.signal(signal.SIGTERM, interrupt)
    raise SystemExit(launch("dx-" + name, local, info, args.cap, mode))


if __name__ == "__main__":
    main()
