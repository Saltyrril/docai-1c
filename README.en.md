<div align="center">

# docai-1c

### Accounting documents → validated fields → 1C

Local field extraction and contract search with source quotations.

[![CI](https://github.com/Saltyrril/docai-1c/actions/workflows/ci.yml/badge.svg?branch=portfolio-p23)](https://github.com/Saltyrril/docai-1c/actions/workflows/ci.yml?query=branch%3Aportfolio-p23)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-059669)](LICENSE)

[Русский](README.md) · **English**

[Quick start](#quick-start) · [Demo](#demo-without-1c) · [Architecture](#architecture) · [Results](#results) · [Documentation](#documentation) · [Licenses](#licenses)

</div>

---

This local document AI service extracts fields from primary accounting documents,
validates them, and sends the results to 1C:Accounting through an HTTP API.
It processes universal transfer documents (UPD), payment invoices, service acceptance
certificates, TORG-12 goods delivery notes and VAT invoices, and answers questions
about contracts with source quotations.
This research and portfolio project measures quality on synthetic data, provides
reproducible experiments, and includes a demo that runs without 1C installed.

| Documents | Validation | Contracts | Integration |
|---|---|---|---|
| Text PDFs, scans, photographs and Russian Federal Tax Service XML 5.03 | Party and bank details, amounts, VAT and field confidence estimates | Hybrid RAG retrieval, reranking and clause-level quotations | FastAPI for 1C and a separate Gradio demo |

> **Scope of the results:** all published evaluations use synthetic data.
> Accuracy on real documents and accountant productivity gains have not been measured.

## Quick start

### System requirements

The reference configuration is the laptop used for the experiments.

| Component | Configuration |
|---|---|
| OS and shell | Windows, PowerShell |
| Processor | AMD Ryzen 5 5600H |
| Graphics | NVIDIA RTX 3050 Laptop, **4 GB VRAM** |
| Memory | **16 GB RAM** |
| Python | **3.12**, with the environment managed by uv |
| Free disk space | A practical allowance is **20 GB**; training requires substantially more |

Install [Git](https://git-scm.com/downloads/win),
[uv](https://docs.astral.sh/uv/getting-started/installation/),
[Ollama for Windows](https://ollama.com/download/windows) and the NVIDIA driver first.
Start Ollama. Initial downloads of dependencies, Chromium and model weights require internet access.

### Install in five commands

Run these in PowerShell from the directory where you want to place the project:

```powershell
git clone --branch portfolio-p23 https://github.com/Saltyrril/docai-1c.git
cd docai-1c
uv sync --locked
.\scripts\setup_demo.ps1
uv run docai demo
```

The demo opens at **[http://127.0.0.1:7861](http://127.0.0.1:7861)**.
The setup script installs Chromium and downloads `qwen3.5:2b-q4_K_M`.
Synthetic examples are generated automatically when the demo starts.

**XML works without Ollama or a GPU.** Text PDFs and scans require the downloaded model;
example generation does not use the GPU. To start without opening a browser:
`uv run docai demo --no-browser`.

<details>
<summary><strong>Does PowerShell block the setup script?</strong></summary>

Replace the fourth command with:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_demo.ps1
```

</details>

## Demo without 1C

The interface is in Russian; the original control labels are included below so you
can follow the steps.

### Document → fields → JSON

1. In **«Документ → поля → JSON»** (Document → fields → JSON), download a synthetic
   example and upload it again, or click its example row.
2. Click **«Извлечь поля»** (Extract fields). Inspect the document fields, confidence
   estimates and their explanations.
3. Review warnings and errors in the JSON, then download the result.

| Highlight | Estimate | Interpretation |
|---|---|---|
| 🟢 Green | ≥ 80% | High confidence estimate |
| 🟡 Yellow | ≥ 50% and < 80% | The field needs review |
| 🔴 Red | < 50% | Low confidence estimate |

Postprocessing calculates these estimates; they **do not guarantee correctness**.
Check the fields against the document.

### Ask about contracts

1. Open **«Спросить про договоры»** (Ask about contracts) and click
   **«Подготовить синтетические договоры»** (Prepare synthetic contracts).
2. The first run downloads the CPU retrieval models. Indexing takes minutes,
   depending on the laptop's speed.
3. Choose an example or enter this question in Russian:

   > До какого числа вносится арендная плата по договору № Д-8637?

   This means: “By what day of the month is rent due under contract No. Д-8637?”

4. The answer includes **quotations, source filenames and clause numbers**.

<details>
<summary><strong>Which files does the demo accept, and where is the data stored?</strong></summary>

The demo accepts **only unmodified files from its own generator**, verified by SHA-256.
Renaming another document does not allow it into the extraction pipeline.
Working files are stored in `data/demo/` and excluded from Git.

The interface listens only on `127.0.0.1`; public sharing and telemetry are disabled.
Once weights have been downloaded, processing runs locally.

</details>

## Document examples

Synthetic printed forms and simulated photographs of the same documents:

| Printed forms | Simulated photographs |
|:---:|:---:|
| [![Synthetic printed forms](reports/samples/grid_clean.jpg)](reports/samples/grid_clean.jpg) | [![Simulated photographs](reports/samples/grid_photo.jpg)](reports/samples/grid_photo.jpg) |

Click an image to open the full version.
Interface screenshots and a GIF will be added after the owner records them;
the [recording guide](docs/PORTFOLIO.md) lists the shots and questions.

## Architecture

### Extraction and loading into 1C

```mermaid
flowchart LR
    F[PDF / image / XML] --> R{Router}
    R -->|text PDF| T[text: text and tables → LLM]
    R -->|scan / photo| V[vision: image → LLM]
    R -->|Tax Service XML 5.03| X[XML: parser + XSD]
    T --> C[Validation and postprocessing]
    V --> C
    X --> C
    C --> API[FastAPI: JSON / HTTP]
    API --> ONE[1C external processing tool]
    C --> UI[Gradio: fields, confidence, JSON]
    classDef input fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef check fill:#d1fae5,stroke:#059669,color:#064e3b
    classDef output fill:#ede9fe,stroke:#7c3aed,color:#2e1065
    class F,R input
    class C check
    class API,ONE,UI output
```

### Contract retrieval — a separate pipeline

```mermaid
flowchart LR
    D[Contracts and internal policies] --> CH[Clause-based chunking]
    CH --> IX[BM25 + CPU embeddings / Chroma]
    Q[Question] --> R{Question router}
    R --> SR[Hybrid retrieval + CPU reranker]
    IX --> SR
    SR --> AN[LLM → answer with quotations]
    R --> SQL[Validated SELECT]
    REG[Document registry / SQLite] --> SQL
    SQL --> AN
    AN --> OUT[FastAPI / Gradio]
    classDef input fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef search fill:#d1fae5,stroke:#059669,color:#064e3b
    classDef output fill:#ede9fe,stroke:#7c3aed,color:#2e1065
    class D,Q,REG input
    class CH,IX,SR,SQL search
    class AN,OUT output
```

Only **one LLM** runs on the GPU at a time through Ollama (`OLLAMA_MAX_LOADED_MODELS=1`).
Embeddings, reranking and OCR run on the CPU. Images are resized to a maximum
long side of **1280 px** before vision inference. XML is parsed without an LLM.
An additional Tesseract OCR route is used for experimental comparisons.

## Results

As of **November 30, 2026**. All datasets are synthetic. Evaluations use different
inputs and sample sizes, so their rows must not be treated as a single comparable test.
Reports include confidence intervals, configurations and error analyses.

| Evaluation | Sample | Main result | Report |
|---|---|---|---|
| **P12 · models and routes** | 300 documents × 9 cells | Q8/text: **41.7%** need no corrections; Q4/text: **38.7%**; **42.3 / 21.6 s/page**. No statistically significant advantage for Q8 was established | [Matrix](reports/2026-11-30_p12_matrix/report.md) |
| **P13 · prompts and validation** | 154 clean test PDFs | **48.7%** need no corrections; cell F1 **91.8%**; **20.1 s/page**; **13.0%** of documents were accepted with undetected errors | [Final evaluation](reports/2026-11-18_p13_test_final/report.md) |
| **P22 · 2B fine-tuning** | 148 test documents: clean / scan / photo | No-correction rate **24.32% → 70.27%**; **54.02 → 28.40 s/page**; fine-tuned 2B peak VRAM **2.57 GiB** | [Paired comparison of four models](reports/2026-11-28_p22_comparison/report.md) |
| **P22 · 0.8B fine-tuning** | The same test sample | No-correction rate **9.46% → 39.86%**; **14.77 → 9.47 s/page** | [Comparison](reports/2026-11-28_p22_comparison/report.md) |
| **P20 · RAG** | 200 questions; 155 with gold retrieval sources | Hybrid retrieval with reranking: recall@5 **85.2%** on those 155 questions | [Retrieval and answer ablations](reports/2026-11-20_p20_rag_eval/report.md) |
| **P20 · additional questions** | 30 questions | Recall@5 **83.3%**; correct answers **13/26**; correct abstentions **3/4** | [Evaluation](reports/2026-11-29_p20_additional_30/manual/report.md) · [Manual review](reports/2026-11-29_p20_additional_30/manual/audit.md) |

The application defaults to the **base Q4_K_M model** (D48), rather than the fine-tuned P22 model.
Fine-tuned weights are not included in the repository;
see [FINETUNE.md](docs/FINETUNE.md) for reproduction instructions.
Accountant productivity gains have not been measured.

## API and development

```powershell
uv run docai serve --port 8000
uv run docai extract path\to\file.pdf --out result.json
uv run pytest
uv run ruff check
```

Swagger: **[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)**.

Tests use stub models, the CPU and temporary data: **Ollama, a GPU and 1C are not required**.
GitHub Actions runs `ruff check` and `pytest` on every push and pull request
on Windows with Python 3.12. Chromium is installed for the printed-form tests.

### Project structure

| Path | Contents |
|---|---|
| `src/docai/` | Extraction, validation, RAG, HTTP API and demo |
| `tests/` | Automated checks |
| `configs/` | Pipeline and experiment settings |
| `reports/` | Metrics, charts and error analyses |
| `onec/` | Source code for 1C external processing tools |
| `data/` | Locally generated data and weights; excluded from Git |

## Documentation

The detailed guides and experiment reports linked below are in Russian.

| Task | Where to read |
|---|---|
| Connect a client to the service | [API contract](docs/API.md) |
| Set up 1C integration | [1C processing tools](onec/README.md) |
| Run an end-to-end demonstration | [Demo walkthrough](docs/DEMO.md) |
| Record a GIF and screenshots | [Portfolio showcase](docs/PORTFOLIO.md) |
| Reproduce experiments | [Experiment plan and limitations](docs/EXPERIMENTS.md) |
| Reproduce fine-tuning | [Fine-tuning guide](docs/FINETUNE.md) |
| Review progress and rationale | [Progress](docs/PROGRESS.md) · [Decisions](docs/DECISIONS.md) |

## Limitations

- **Real documents have not been labeled yet.** Transfer of synthetic-data results
  to real documents has not been evaluated.
- **Extraction errors are possible.** The model can invent values; JSON output and
  green confidence highlights still require human review.
- **RAG does not guarantee a correct answer.** It can select an outdated contract version,
  abstain incorrectly or give an unsupported answer. Independently authored owner questions
  remain at **0/30**; the 30 additional questions do not replace them.
- **Hardware imposes limits.** The 4B model was excluded because of VRAM requirements.
  Fine-tuning 2B requires an external GPU, such as Google Colab; only 0.8B can be
  fine-tuned locally on the reference laptop.
- **1C and Tesseract are not bundled.** OCR requires Tesseract and `rus.traineddata`;
  the browser demo uses automatic XML / text / vision routes.
- **The demo is for one local user.** A public service with authentication and
  production deployment are outside this step's scope.
- **The manual demonstration has not been documented yet.** The owner's independent
  walkthrough and the duration of the full human-assisted cycle have not been measured.

See [EXPERIMENTS.md](docs/EXPERIMENTS.md#ограничения-итоговой-работы) for the criteria
for resolving these limitations.

## Licenses

Project code is **[MIT](LICENSE)**. Qwen3.5, Qwen3-Embedding and the rerankers used here
are licensed under **Apache-2.0**. Libraries, dictionaries and external programs
retain their own licenses.

| Component | Relevant terms |
|---|---|
| Morphological dictionary | Data is licensed under **CC-BY-SA-3.0** |
| Some transitive dependencies | Include components under **MPL-2.0** |
| Separate training environment | Includes **LGPL-3.0-or-later** components |

See the [license review](docs/LICENSES.md) for details and primary sources.
The [inventory of 144 installed packages](reports/2026-11-30_p23_portfolio/licenses.md)
records the versions checked. The project's MIT license does not replace third-party licenses.
