import base64
import json
import random
from pathlib import Path

import pytest

from docextract.remote import RemoteOnlyError
from docextract.vllm_engine import require_remote


def test_rental_opt_in_requires_linux_and_gpu(monkeypatch):
    for name in ("KAGGLE_KERNEL_RUN_TYPE", "MODAL_TASK_ID", "COLAB_RELEASE_TAG"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DOCEXTRACT_RENTED_GPU", "1")
    monkeypatch.setattr("docextract.vllm_engine.sys.platform", "darwin")
    monkeypatch.setattr(Path, "is_char_device", lambda self: True)
    with pytest.raises(RemoteOnlyError):
        require_remote()
    monkeypatch.setattr("docextract.vllm_engine.sys.platform", "linux")
    assert require_remote() == "rented"
    monkeypatch.setattr(Path, "is_char_device", lambda self: False)
    with pytest.raises(RemoteOnlyError):
        require_remote()


def test_admission_and_official_command(tmp_path):
    pytest.importorskip("extract_bench")
    from runtimes.colab.official import PILOT, command

    cmd = command(tmp_path / "data", tmp_path / "output", True)
    order = sorted(PILOT)
    random.Random(int(cmd[cmd.index("--shuffle_seed") + 1])).shuffle(order)
    assert order[:3] == list(PILOT[:3])
    assert len(order[3:]) == 10
    assert cmd[cmd.index("--max_concurrent_pages") + 1] == "50"
    full = command(tmp_path / "all", tmp_path / "clean", False)
    assert "--shuffle_seed" not in full
    assert full[:3] == ["extract-bench", "run", "docextract_qwen3_8_27b_fp8"]


def test_fresh_batches_and_citations(tmp_path):
    pytest.importorskip("extract_bench")
    from reportlab.pdfgen.canvas import Canvas

    from docextract.models import GenerationResult
    from runtimes.colab.official_server import CONFIG, decode_request, engine_options, run_group

    class Engine:
        identity = {"backend": "fixture"}
        calls = 0

        def generate_batch(self, tasks):
            self.calls += len(tasks)
            return [GenerationResult(raw_text='{"invoice": "A-17"}', finish_reason="stop") for _ in tasks]

    class Recognizer:
        identity = {"engine": "fixture"}

        def __call__(self, images):
            return [[] for _ in images]

    pdf = tmp_path / "invoice.pdf"
    canvas = Canvas(str(pdf), invariant=1)
    canvas.drawString(48, 740, "Invoice A-17")
    canvas.save()
    payload = {
        "pdf": base64.b64encode(pdf.read_bytes()).decode(),
        "schema": {"type": "object", "properties": {"invoice": {"type": "string"}}},
    }
    with pytest.raises(ValueError):
        decode_request(json.dumps({**payload, "expected_output": {}}).encode())
    config = json.loads(CONFIG.read_text())
    opts = engine_options(config)
    assert (opts["arm"], opts["max_new_tokens"], opts["max_num_seqs"]) == ("d", 32768, 64)
    engine = Engine()
    for _ in range(2):
        request = decode_request(json.dumps(payload).encode())
        run_group([request], engine, Recognizer(), config, "test")
        result = request.response.result(timeout=1)
        assert result["data"]["invoice"] == "A-17"
        citation = result["citations"][0]
        assert citation["field_path"] == "invoice" and citation["page"] == 1
        assert len(citation["bbox"]) == 4 and all(0 <= x <= 1 for x in citation["bbox"])
    assert engine.calls == 2
