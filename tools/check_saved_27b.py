"""Offline wiring check only. No inference, invented citations or leaderboard output."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from extract_bench.evaluation.evaluators.extract import ExtractEvaluator
from extract_bench.evaluation.score_case import load_extract_test_case
from extract_bench.inference.pipelines import get_pipeline
from extract_bench.inference.providers.registry import create_provider
from extract_bench.schemas.pipeline_io import InferenceRequest, RawInferenceResult
from official_runner import PIPELINE, ROOT, SCORER
from prepare_benchmark import REVISION, metadata, sha256

from docextract.contracts import digest


def evaluate(item):
    case_id, split, row, data = item
    pipeline = get_pipeline(PIPELINE)
    provider = create_provider(pipeline)
    now = datetime.now(UTC)
    raw = RawInferenceResult(
        request=InferenceRequest(example_id=case_id, source_file_path=row["pdf"], product_type="extract"),
        pipeline=pipeline,
        pipeline_name=PIPELINE,
        product_type="extract",
        raw_output={"data": data, "citations": []},
        started_at=now,
        completed_at=now,
        latency_in_ms=0,
    )
    prediction = provider.normalize(raw)
    # The saved files have no source PDF. Give the official loader an explicit source path.
    with TemporaryDirectory() as folder:
        sidecar = Path(folder) / "document.test.json"
        payload = {k: json.loads(row[k]) for k in ("data_schema", "expected_output")}
        rules = json.loads(row.get("field_rules") or "{}")
        payload["test_rules" if isinstance(rules, list) else "_field_rules"] = rules
        sidecar.write_text(json.dumps(payload))
        case = load_extract_test_case(sidecar, source_file=Path(row["pdf"]))
        result = ExtractEvaluator().evaluate(prediction, case)
    score = next(m.value for m in result.metrics if m.metric_name == "extract_unified_value_f1")
    return {"id": case_id, "split": split, "value_f1": score}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    answers = {}
    for session in ("full-27b", "full-27b-rest", "full-27b-last"):
        path = ROOT / "artifacts/probes" / session / "answers.json"
        for row in json.loads(path.read_text())["outputs"]:
            answers[row["id"]] = json.loads(row["raw_text"])
    tasks = []
    for entry in metadata()["files"]:
        path = args.snapshot / entry["path"]
        if sha256(path) != entry["sha256"]:
            raise ValueError(f"Snapshot mismatch for {path.name}")
        for line in path.read_text().splitlines():
            row = json.loads(line)
            key = digest(row["id"])[:16]
            tasks.append((key, path.stem, row, answers.pop(key)))
    if len(tasks) != 370 or answers:
        raise ValueError("Saved predictions do not match the 370 cases")
    with ProcessPoolExecutor(max_workers=4) as workers:
        rows = list(workers.map(evaluate, tasks))
    scores = {
        group: 100 * mean(r["value_f1"] for r in rows if group in ("all", r["split"]))
        for group in ("all", "short", "medium", "long")
    }
    report = {"dataset": REVISION, "scorer": SCORER, "replay_only": True, "scores": scores, "cases": rows}
    args.output.write_text(json.dumps(report, indent=2))
    print(scores)
    if abs(scores["all"] - 96.63) > 0.3:
        raise SystemExit("Inspect the discrepancy before renting a GPU")


if __name__ == "__main__":
    main()
