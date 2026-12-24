"""Loopback worker for the official ExtractBench provider. Only PDF bytes and schema cross the API."""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import threading
import time
import traceback
from concurrent.futures import Future
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Empty, Queue
from tempfile import TemporaryDirectory

from docextract.batch import run_batch
from docextract.integrations.extractbench import project_result
from docextract.parsing.ocr import DoctrRecognizer, OcrFallbackParser
from docextract.vllm_engine import VllmCitedEngine, require_remote

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "manifests/colab/full-27b-last.json"


@dataclass
class Request:
    pdf: bytes
    schema: dict
    response: Future


def decode_request(body: bytes) -> Request:
    payload = json.loads(body)
    if set(payload) != {"pdf", "schema"} or not isinstance(payload["schema"], dict):
        raise ValueError("Expected a PDF and schema")
    pdf = base64.b64decode(payload["pdf"], validate=True)
    if b"%PDF-" not in pdf[:1024]:
        raise ValueError("Not a PDF")
    return Request(pdf, payload["schema"], Future())


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/extract":
            self.send_error(404)
            return
        try:
            request = decode_request(self.rfile.read(int(self.headers["Content-Length"])))
        except (TypeError, ValueError, KeyError):
            self.send_error(400)
            return
        self.server.pending.put(request)
        try:
            body = json.dumps(request.response.result(), allow_nan=False).encode()
        except Exception:
            self.send_error(500, "Extraction failed")
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class Server(ThreadingHTTPServer):
    request_queue_size = 32

    def __init__(self, port):
        self.pending = Queue()
        super().__init__(("127.0.0.1", port), Handler)


def engine_options(config: dict) -> dict:
    keys = (
        "arm",
        "max_model_len",
        "max_new_tokens",
        "gpu_memory_utilization",
        "max_num_seqs",
        "dtype",
        "speculative_tokens",
        "quantization",
        "kv_cache_dtype",
    )
    return {
        **{key: config[key] for key in keys},
        "manifest": ROOT / "manifests/model-research.json",
        "max_images": config["max_document_pages"],
    }


def run_group(requests: list[Request], engine, recognizer, config, revision):
    """One fresh generation store per group. Release each response as soon as it is assembled."""
    with TemporaryDirectory(prefix="docextract-") as folder:
        root = Path(folder)
        images = root / "images"
        cases = []
        for i, request in enumerate(requests):
            pdf = root / f"{i}.pdf"
            pdf.write_bytes(request.pdf)
            cases.append((str(i), pdf, request.schema))

        def finish(key, result):
            response = requests[int(key)].response
            if isinstance(result, str):
                print("Document failed:", result[:240], flush=True)
                response.set_exception(RuntimeError(result))
                return
            try:
                projected = project_result(result)
                response.set_result(
                    {
                        "revision": revision,
                        "data": projected.extracted_data,
                        "citations": [
                            c.model_dump(exclude_none=True, exclude={"metadata"})
                            for c in projected.field_citations
                        ],
                        "status": result.completion.status,
                        "num_pages": len(result.snapshot.pages),
                        "usage": result.usage.model_dump(exclude_none=True),
                    }
                )
            except Exception as exc:
                traceback.print_exc()
                response.set_exception(exc)

        (variant,) = config["variants"]
        outcomes = run_batch(
            cases,
            root=root,
            engine=engine,
            on_result=finish,
            parser=OcrFallbackParser(recognizer, image_store=images),
            page_images=images,
            protocol=variant["protocol"],
            ocr_text=variant["ocr_text"],
            max_window_chars=config["max_window_chars"],
            max_schema_chars=config["max_schema_chars"],
        )
        for key, outcome in outcomes.items():
            if not requests[int(key)].response.done():
                finish(key, outcome)


def serve(server, engine, recognizer, config, revision):
    threading.Thread(target=server.serve_forever, daemon=True).start()
    while True:
        group = [server.pending.get()]
        # Only documents admitted by the official page budget can be in this queue.
        until = time.monotonic() + 0.35
        while time.monotonic() < until:
            try:
                group.append(server.pending.get(timeout=max(0, until - time.monotonic())))
            except Empty:
                break
        print(f"Starting batch of {len(group)}", flush=True)
        try:
            run_group(group, engine, recognizer, config, revision)
        except Exception as exc:
            for request in group:
                if not request.response.done():
                    request.response.set_exception(exc)
            raise
        del group


def source_revision():
    archive_revision = ROOT / "SOURCE_COMMIT"
    if archive_revision.exists():
        return archive_revision.read_text().strip()
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        raise RuntimeError("The server needs a clean checkout")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--ready", type=Path)
    args = parser.parse_args()
    require_remote()
    revision = source_revision()
    config = json.loads(CONFIG.read_text())
    engine = VllmCitedEngine(**engine_options(config), cache_root=args.cache)
    recognizer = DoctrRecognizer(device="cuda")
    with Server(args.port) as server:
        if args.ready:
            args.ready.write_text(json.dumps({"revision": revision, "identity": engine.identity}))
        print(f"Serving {revision} on loopback port {args.port}", flush=True)
        serve(server, engine, recognizer, config, revision)


if __name__ == "__main__":
    main()
