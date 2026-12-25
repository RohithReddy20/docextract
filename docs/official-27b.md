# Timed Qwen3.8-27B extraction

Use the local ExtractBench checkout with the docextract provider commit. The Colab driver
archives the two Git commits, puts only the provider and its two registrations on the pinned
ExtractBench release, and runs the official CLI. The scoring code and runner come from the
revision in `manifests/references.json`. The runner reads v1.2 sidecars. The loopback worker
receives only PDF bytes and the original schema. The timer covers queuing, OCR, generation,
follow-up requests and citation projection. A failed call is recorded without a second attempt.

The worker reads the options in `manifests/colab/full-27b-last.json`, ignoring the historical
IDs, resume aliases and time limit. Each admitted group gets a new temporary workspace.
Only completed results persist. The checkpoint on the laptop contains the runner files and
admission log. The driver never sends old answers or pilot generations to the GPU.

From this repo, set `BENCH` to the absolute path of the local benchmark checkout. Prepare
the archive without starting a VM, then run the pilot on an idle Colab account.

```sh
uv run --extra benchmark python tools/colab_official.py pilot --bench "$BENCH" --prepare-only
caffeinate -i uv run --extra benchmark python tools/colab_official.py pilot --bench "$BENCH" --cap 15
```

Use the remaining pilot allowance for `--cap` if an earlier session used any units. Review
`artifacts/official/pilot-*/session.json` for the two commits, dataset, scorer, rate and balance.
The pilot order is fixed before scoring. Three large PDFs run alone, then ten PDFs sharing
a 50-page budget. Check `_admission_events.jsonl` and every `.result.json` latency. The full
run requires separate approval. It uses the same settings without the pilot filter or shuffle.
A fresh full run never reads the pilot results. After a disconnect, retain finished outputs and
failures, and restart interrupted documents from empty workspaces on identical hardware and code.

For an independent GPU host, install `runtimes/colab/requirements.txt` on Linux. Set
`DOCEXTRACT_RENTED_GPU=1` only on the rented NVIDIA machine. The worker binds to loopback.
Start it in a clean, pinned checkout with `PYTHONPATH=src python -m runtimes.colab.official_server
--cache /var/tmp/docextract-models`. Point the runner at `http://127.0.0.1:8765` with
`DOCEXTRACT_SERVER_URL`. The Mac remains blocked from model execution.

## The revision after the first full run

The first run of all 370 documents used commit `2f20ef2`. Two scans failed in it, and its results were known when
this revision was made. To find the causes, the code, logs, request counts and repeated rows of the two scans and
their clean versions were examined, not the expected answers. These four documents were added to
`manifests/dev-seen-cases.json`.

- `long/real_imedia_full_corrupted`: docTR moved all 114 pages, and then every word on them, to the GPU at once and
  ran out of memory. It now gets two pages at a time, which is the batch of its detection network anyway. On made-up
  pages the words, boxes and confidences are identical.
- `long/real_ftx_full_corrupted`: 13,469 rows were too many for the row matching of the official scorer, which left
  the document out. On 21 of its 114 pages the model had repeated one row up to the output limit. Requests for single
  pages showed a scan without its recognized text, which requests for whole documents do show. They now show it too.
  In the routing of the first run this concerns at most eight documents.

Model, prompts, output limits, repeated requests, runner and scorer are unchanged. No answer is filtered, trimmed or
chosen by its content, so a page on which the model gets stuck keeps its repeated rows. Whether the scan stays under
the scorer's limit has to be measured.

Known and unchanged: if every answer for the same page of a table is cut off, reading on asks for that page again until
the document fails after 48 passes. This did not happen in the first run.
