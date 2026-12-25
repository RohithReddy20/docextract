"""Long tables on scans: what the requests for their pages show, that every answer is kept as it was
given, and that text recognition takes a long scan a few pages at a time."""

import json
import sys
from types import SimpleNamespace

import pytest
from PIL import Image
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

from docextract.models import GenerationResult
from docextract.oneshot import extract_oneshot, page_output_cap
from docextract.parsing.ocr import DoctrRecognizer, OcrFallbackParser

MB = 1024**2
SCHEMA = {
    "type": "object",
    "properties": {
        "rows": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "address": {"type": "string"}},
            },
        }
    },
}
ENGINE_LIMIT = 32768
FILE = ("Name on File", "Address on File")  # a row that a page can print many times


def firm(n):
    return f"Creditor {n:03d} Ltd", f"{n} Example Street"


def answer(rows, end="]}"):
    listed = ", ".join(json.dumps({"name": name, "address": address}) for name, address in rows)
    return '{"rows": [' + listed + end


def table(tmp_path, pages, scanned):
    """A PDF with these rows on each page, `scanned` (per page) as an image, and what reads the images."""
    path = tmp_path / "table.pdf"
    canvas = Canvas(str(path), pagesize=(612, 792), invariant=1)
    for rows, image in zip(pages, scanned, strict=True):
        if image:
            blank = Image.new("RGB", (850, 1100), "white")
            canvas.drawImage(ImageReader(blank), 0, 0, width=612, height=792)
        else:
            for n, (name, address) in enumerate(rows):
                canvas.drawString(40, 770 - 12 * n, name)
                canvas.drawString(300, 770 - 12 * n, address)
        canvas.showPage()
    canvas.save()

    class Reader:
        identity = {"engine": "made-up", "version": "1"}

        def __call__(self, images):
            read = [rows for rows, image in zip(pages, scanned, strict=True) if image]
            assert len(images) == len(read)
            return [
                [
                    {
                        "text": word,
                        "box": (left + 0.05 * n, 0.02 + 0.015 * y, left + 0.05 * n + 0.04, 0.03 + 0.015 * y),
                        "line": (0, y),
                        "confidence": 0.99,
                    }
                    for y, row in enumerate(rows)
                    for left, text in zip((0.05, 0.5), row, strict=True)
                    for n, word in enumerate(text.split())
                ]
                for rows in read
            ]

    return path, OcrFallbackParser(Reader())


class Scripted:
    """Gives the listed answers in turn. The first is to the whole document and is cut off at once."""

    identity = {"backend": "scripted", "version": "1", "generation": {"max_new_tokens": ENGINE_LIMIT}}

    def __init__(self, *answers, whole='{"rows": [{"name": "Cred'):
        self.answers, self.tasks = [(whole, "length"), *answers], []

    def generate_cited(self, task):
        self.tasks.append(task)
        text, finish = self.answers.pop(0)
        return GenerationResult(
            raw_text=text,
            finish_reason=finish,
            input_tokens=1,
            output_tokens=(task.max_tokens or ENGINE_LIMIT) if finish == "length" else 10,
        )


def read(tmp_path, pages, model, scanned=True, ocr_text=True):
    scanned = scanned if isinstance(scanned, list) else [scanned] * len(pages)
    path, parser = table(tmp_path, pages, scanned)
    result = extract_oneshot(
        path, SCHEMA, workspace=tmp_path / "run", backend=model, parser=parser, ocr_text=ocr_text
    )
    assert not model.answers
    return [(row["name"], row["address"]) for row in result.data["rows"]], result


@pytest.mark.parametrize("ocr_text", [True, False])
def test_the_request_for_a_scanned_page_shows_its_recognized_text(tmp_path, ocr_text):
    pages = [[firm(n) for n in range(start, start + 30)] for start in (0, 30)]
    model = Scripted(*[(answer(rows), "stop") for rows in pages])
    rows, result = read(tmp_path, pages, model, ocr_text=ocr_text)
    assert rows == [*pages[0], *pages[1]] and not result.unresolved
    first, second = [task.page_texts[0] for task in model.tasks[1:]]
    # Without the option the page's image stands alone, as before.
    assert ("Creditor 029 Ltd 29 Example Street" in first) == ocr_text
    assert ("Creditor 030 Ltd 30 Example Street" in second) == ocr_text
    assert "Creditor 030" not in first and "Creditor 029" not in second
    # A scanned page is asked once either way, up to the engine's own limit.
    assert [task.max_tokens for task in model.tasks] == [None] * 3


def test_a_table_read_on_into_a_scanned_page_shows_its_recognized_text(tmp_path):
    pages = [[firm(n) for n in range(start, start + 30)] for start in (0, 30, 60)]
    model = Scripted(
        (answer(pages[0][20:]), "stop"),
        (answer(pages[1][:12], ', {"na'), "length"),  # cut off on the scanned page
        (answer(pages[1][12:]), "stop"),
        (answer(pages[2]), "stop"),
        whole=answer(pages[0][:20], ', {"na'),
    )
    rows, result = read(tmp_path, pages, model, scanned=[False, True, False])
    assert rows == [*pages[0], *pages[1], *pages[2]]
    assert [task.page_numbers for task in model.tasks[1:]] == [(1,), (2,), (2,), (3,)]
    assert "Creditor 059 Ltd 59 Example Street" in model.tasks[2].page_texts[0]


MANY = [firm(n) for n in range(60)]
EQUAL = [firm(1), *[FILE] * 50, firm(2)]


@pytest.mark.parametrize("scanned", [True, False])
@pytest.mark.parametrize(
    ("page", "given", "finish"),
    [
        (MANY, MANY, "stop"),
        (EQUAL, EQUAL, "stop"),  # equal rows, all of them printed
        (MANY, MANY[:55], "length"),  # truly longer than the engine's limit
        (EQUAL, EQUAL[:40], "length"),
        (EQUAL, EQUAL[:51] + [FILE] * 250, "length"),  # the model goes on repeating a row
    ],
)
def test_every_row_of_a_page_answer_is_kept(tmp_path, scanned, page, given, finish):
    """No row is filtered, trimmed or replaced, printed or not, and a cut-off is reported."""
    last = (answer(given, "]}" if finish == "stop" else ', {"name'), finish)
    # A page with its own text is asked under a limit first. When it reaches that, the second answer,
    # up to the engine's limit, takes the place of the first whatever the two hold.
    limited = [] if scanned else [(answer(given[:15], ', {"na'), "length")]
    model = Scripted(*limited, last)
    rows, result = read(tmp_path, [page], model, scanned)
    assert rows == given
    assert any("cut off" in item.reason for item in result.unresolved) == (finish == "length")
    if not scanned:
        assert model.tasks[1].max_tokens == page_output_cap(model.tasks[1].page_texts[0]) < ENGINE_LIMIT
        assert model.tasks[1].page_texts == model.tasks[2].page_texts
    assert model.tasks[-1].max_tokens is None


def test_every_row_of_a_scanned_table_cites_its_own_line(tmp_path):
    pages = [[firm(1), FILE, FILE, FILE, firm(2)], [FILE, firm(3), FILE]]
    model = Scripted(*[(answer(rows), "stop") for rows in pages])
    rows, result = read(tmp_path, pages, model)
    assert rows == [*pages[0], *pages[1]]
    atoms = result.snapshot.atom_index()
    places = []
    for number, (name, address) in enumerate(rows):
        found = {
            item.pointer.rsplit("/", 1)[1]: item
            for item in result.field_evidence
            if item.pointer.startswith(f"/rows/{number}/")
        }
        assert (found["name"].source_lexeme, found["address"].source_lexeme) == (name, address)
        cited = [atoms[atom] for item in found.values() for atom in item.source_atom_ids]
        assert {atom.source_channel for atom in cited} == {"ocr"}
        places.append({(atom.page_index, round(atom.polygon[0][1])) for atom in cited})
    assert all(len(place) == 1 for place in places)  # one line of one page for each row
    assert len(set().union(*places)) == len(rows)  # and no line for two rows
    assert [next(iter(place))[0] for place in places] == [0] * 5 + [1] * 3


class Card:
    """What is free on a GPU, and what one process holds. PyTorch keeps memory that its tensors no longer
    use in its cache: the process can use it again, and no other process can take it."""

    def __init__(self, free):
        self.free, self.held = free, 0

    def use(self, amount):
        more = max(0, amount - self.held)
        if more > self.free:
            raise RuntimeError("CUDA out of memory")
        self.free, self.held = self.free - more, self.held + more


@pytest.fixture
def card(monkeypatch):
    """docTR 1.1.0 as far as its tensors go, with the sizes measured for its two networks."""
    card = Card(3000 * MB)  # about what the model left free when the 114-page scan failed
    card.calls = []

    class Model:
        def to(self, device):
            return self

        def __call__(self, pages):
            card.calls.append(len(pages))
            words = sum(1100 for page in pages if page.shape[0] > 256)
            card.use(12 * MB * len(pages) + 365 * MB * min(2, len(pages)))
            card.use(48 * 1024 * words + 262 * MB)
            word = SimpleNamespace(value="legible", confidence=0.99, geometry=((0, 0), (1, 1)))
            block = SimpleNamespace(lines=[SimpleNamespace(words=[word])])
            return SimpleNamespace(pages=[SimpleNamespace(blocks=[block]) for _ in pages])

    models = SimpleNamespace(ocr_predictor=lambda **options: Model())
    cudnn = SimpleNamespace(cudnn=SimpleNamespace(enabled=True))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(backends=cudnn))
    monkeypatch.setitem(sys.modules, "doctr", SimpleNamespace(__version__="1.1.0", models=models))
    monkeypatch.setitem(sys.modules, "doctr.models", models)
    monkeypatch.setattr("docextract.vllm_engine.require_remote", lambda: "test")
    return card


SCAN = [Image.new("RGB", (1700, 2200), "white")] * 114


def test_a_long_dense_scan_needs_no_more_gpu_memory_than_the_first_read(card):
    recognizer = DoctrRecognizer()
    held, card.free = card.held, 0  # the model's process has grown and taken all that was left
    assert [len(words) for words in recognizer(SCAN)] == [1] * 114
    assert card.held == held and card.calls == [2] * 58


def test_all_pages_in_one_call_run_out_of_gpu_memory(card):
    """The failure that reading in pairs avoids, so that the test above cannot pass for another reason."""
    with pytest.raises(RuntimeError, match="out of memory"):
        DoctrRecognizer()._read(SCAN)


def test_pages_come_back_in_their_order(monkeypatch):
    recognizer, groups = object.__new__(DoctrRecognizer), []

    def few(images):
        groups.append(list(images))
        return [[{"text": image, "confidence": 0.99, "box": (0, 0, 1, 1)}] for image in images]

    monkeypatch.setattr(recognizer, "_read", few, raising=False)
    names = [f"page {n}" for n in range(5)]
    assert [words[0]["text"] for words in recognizer(names)] == names
    assert groups == [names[:2], names[2:4], names[4:]]
    assert recognizer([]) == []
