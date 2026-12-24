"""Prepare a pinned runner input, launch a fresh GPU worker and invoke extract-bench run."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from extract_bench.data.download import _write_sidecar, download_dataset

from docextract.integrations.extractbench import DATASET_REVISION

ROOT = Path(__file__).resolve().parents[2]
PIPELINE = "docextract_qwen3_8_27b_fp8"
# The last ten files have exactly 50 pages together. The three longer ones run alone.
PILOT = (
    "long/real_ftx_full_corrupted",
    "long/real_oklahoma_unclaimed_2024",
    "long/real_ofac_ssi_full",
    "medium/cabrera-2021",
    "medium/13f__nalls_sherbakoff_2025q4",
    "short/00581-2011-p0050",
    "short/00581-2011-p0052",
    "short/00581-2011-p0098",
    "short/02-10121 H-12 7-2-2024 F-22628",
    "short/07021-2016-p0014",
    "short/07021-2016-p0018",
    "short/P4-83-199_29",
    "short/uillinois_rate_card_carpool_2024",
)


def prepare(data: Path, snapshot: Path, pilot: bool):
    """Only the runner handles sidecars. The server gets the PDF and original schema via HTTP."""
    if not pilot:
        download_dataset(data_dir=data, revision=DATASET_REVISION)
    else:
        from huggingface_hub import hf_hub_download

        def download(name):
            path = snapshot / name
            if not path.exists():
                hf_hub_download(
                    "llamaindex/ExtractBench",
                    name,
                    repo_type="dataset",
                    revision=DATASET_REVISION,
                    local_dir=snapshot,
                    token=False,
                )
            return path

        selected = {}
        for split in ("short", "medium", "long"):
            with download(split + ".jsonl").open() as lines:
                for line in lines:
                    row = json.loads(line)
                    if row["id"] in PILOT:
                        selected[row["id"]] = row
        if set(selected) != set(PILOT):
            raise ValueError("Pilot documents missing from snapshot")
        with ThreadPoolExecutor(5) as pool:
            list(pool.map(download, [row["pdf"] for row in selected.values()]))
        for row in selected.values():
            _write_sidecar(row, data / row["category"], snapshot)
    if len(list(data.rglob("*.test.json"))) != (len(PILOT) if pilot else 370):
        raise ValueError("Unexpected dataset size")


def command(data: Path, output: Path, pilot: bool):
    # A fixed permutation of the sorted pilot IDs puts FTX, Oklahoma and OFAC first, in order.
    return [
        "extract-bench",
        "run",
        PIPELINE,
        "--input_dir",
        str(data),
        "--output_dir",
        str(output),
        "--max_concurrent",
        "10",
        "--max_concurrent_pages",
        "50",
        "--open_report=False",
        "--verbose",
        *(["--shuffle_seed", "1756"] if pilot else []),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["pilot", "full"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pilot = args.mode == "pilot"
    data = args.out.parent / "dataset" / args.mode
    output = args.out / "output"
    ready = args.out / "worker.json"
    if ready.exists() or output.exists():
        raise SystemExit("Use an empty run directory")
    args.out.mkdir(parents=True, exist_ok=True)
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version,power.limit", "--format=csv"], text=True
    )
    (args.out / "hardware.csv").write_text(gpu)
    print(gpu, flush=True)
    worker = subprocess.Popen(
        [
            sys.executable,
            "-u",
            "-m",
            "runtimes.colab.official_server",
            "--cache",
            "/content/models",
            "--ready",
            str(ready),
        ]
    )
    try:
        prepare(data, args.out.parent / "snapshot", pilot)
        while not ready.exists():
            if worker.poll() is not None:
                raise RuntimeError("GPU worker exited during setup")
            time.sleep(2)
        cmd = command(data, output, pilot)
        (args.out / "command.json").write_text(json.dumps(cmd))
        print("Running", *cmd, flush=True)
        env = dict(os.environ, DOCEXTRACT_SERVER_URL="http://127.0.0.1:8765")
        with subprocess.Popen(cmd, env=env) as runner:
            while runner.poll() is None:
                if worker.poll() is not None:
                    runner.terminate()
                    raise RuntimeError("GPU worker stopped before runner exit")
                time.sleep(2)
            if runner.returncode:
                raise SystemExit(runner.returncode)
        count = len(list(output.rglob("*.result.json")))
        print(f"Saved {count} results", flush=True)
        if count != (len(PILOT) if pilot else 370):
            raise RuntimeError("Incomplete run. Inspect all failures and timeouts")
    finally:
        worker.terminate()
        try:
            worker.wait(timeout=15)
        except subprocess.TimeoutExpired:
            worker.kill()
            worker.wait()


if __name__ == "__main__":
    main()
