# docai-1c

[Русский README](README.md) · [CI](https://github.com/Saltyrril/docai-1c/actions/workflows/ci.yml) · [MIT](LICENSE)

A local document AI service extracts accounting fields, validates them, and sends JSON to 1C:Accounting through an HTTP API.
It also answers questions about contracts with source quotations, and provides a Gradio demo for visitors without 1C.
This research and portfolio project uses reproducible synthetic datasets; accuracy on real documents has not been established.

## Run on Windows

Reference laptop: Ryzen 5 5600H, RTX 3050 Laptop with 4 GB VRAM, 16 GB RAM.
Install Git, [uv](https://docs.astral.sh/uv/getting-started/installation/) and
[Ollama](https://ollama.com/download/windows), start Ollama, and allow about 20 GB of disk space.
Python 3.12 is managed by uv. Run these five PowerShell commands:

```powershell
git clone --branch portfolio-p23 https://github.com/Saltyrril/docai-1c.git
cd docai-1c
uv sync --locked
.\scripts\setup_demo.ps1
uv run docai demo
```

Open [localhost:7861](http://127.0.0.1:7861). The setup script installs Chromium and pulls
`qwen3.5:2b-q4_K_M`. Select a generated XML, PDF or scan, extract fields, inspect confidence
and download JSON. Only byte-identical generated samples are accepted. XML requires no model.
For contract questions, use the second tab and prepare its synthetic index first;
CPU search models are downloaded on first use. Answers include quotations and clause references.
One LLM runs on GPU; embeddings and reranking run on CPU. Data stays in ignored `data/demo/`.

## Results and design

| Evaluation | Synthetic test result | Report |
|---|---|---|
| P13, 154 clean PDFs | 48.7% documents need no corrections; cell F1 91.8%; 20.1 s/page | [Report](reports/2026-11-18_p13_test_final/report.md) |
| P22, 148 mixed PDFs/scans/photos | 2B fine-tuning: 24.32% → 70.27% need no corrections; 54.02 → 28.40 s/page | [Comparison](reports/2026-11-28_p22_comparison/report.md) |
| P20, 200 questions | Hybrid retrieval + reranker recall@5 85.2% on 155 questions with gold sources | [Ablations](reports/2026-11-20_p20_rag_eval/report.md) |

See the [Mermaid architecture](README.md#архитектура), [synthetic document previews](README.md#как-выглядят-документы),
[capture checklist](docs/PORTFOLIO.md), [API](docs/API.md), and [1C integration](onec/README.md).
The default model remains the base Q4 model; fine-tuned weights are not bundled.
Results across different evaluations are not directly comparable. Confidence is a heuristic,
not a correctness guarantee; extraction and RAG can fail and require human review.
No independent real-document evaluation or measured accountant productivity gain is claimed.

`uv run pytest` and `uv run ruff check` run without GPU, Ollama or 1C;
model calls are stubbed. CI runs both on every push and pull request on Windows/Python 3.12.

Project code: [MIT](LICENSE). Models: Apache-2.0. Dependencies keep their own licenses,
including dictionary data under CC-BY-SA-3.0, some transitive MPL components and LGPL tools
in the separate training environment. See [license review](docs/LICENSES.md) and
the [package inventory](reports/2026-11-30_p23_portfolio/licenses.md).
