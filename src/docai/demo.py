"""Локальная витрина: только воспроизводимые синтетические примеры, без 1С."""

import hashlib
import html
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Annotated

import typer

from docai.extract.config import load_config
from docai.extract.pipeline import extract
from docai.extract.result import ExtractionResult
from docai.rag.config import load_rag_config
from docai.rag.pipeline import AskResult, RagPipeline

ROOT = Path("data/demo")
MAX_BYTES = 20 * 1024 * 1024


def prepare_samples(root: Path = ROOT) -> list[Path]:
    """Создать УПД XML, PDF и скан из одного синтетического документа."""
    from docai.edo import upd_to_xml
    from docai.render.engine import Decor, Renderer
    from docai.schemas.common import DocType
    from docai.synth.generator import generate_document

    root.mkdir(parents=True, exist_ok=True)
    doc = next(
        item.document
        for i in range(1, 1000)
        if (item := generate_document(42, i, error_rate=0)).document.doc_type == DocType.UPD
        and len(item.document.lines) <= 5
    )
    xml = root / "synthetic_upd.xml"
    xml.write_bytes(upd_to_xml(doc))
    with Renderer() as renderer:
        rendered = renderer.render(doc, variant=1, decor=Decor(None, None, None))
    pdf = root / "synthetic_upd.pdf"
    pdf.write_bytes(rendered.pdf)
    import pypdfium2 as pdfium

    with pdfium.PdfDocument(rendered.pdf) as document:
        page = document[0]
        bitmap = page.render(scale=1.5)
        try:
            bitmap.to_pil().save(root / "synthetic_scan.png")
        finally:
            bitmap.close()
            page.close()
    return [xml, pdf, root / "synthetic_scan.png"]


def render_fields(result: ExtractionResult) -> str:
    """Экранировать значения и показать оценку P10 с текстовой легендой."""
    rows = []
    if result.postprocess:
        for field in result.postprocess.fields:
            score = field.confidence
            color, label = (
                ("#dcfce7", "высокая")
                if score >= 0.8
                else ("#fef3c7", "проверить")
                if score >= 0.5
                else ("#fee2e2", "низкая")
            )
            cells = [
                field.field,
                field.value or "—",
                f"{score:.0%} · {label}",
                "; ".join(field.reasons),
            ]
            rows.append(
                f'<tr style="background:{color};color:#111827">'
                + "".join(f"<td>{html.escape(cell)}</td>" for cell in cells)
                + "</tr>"
            )
    if not rows:
        return "<p>Нет оценок полей. Проверьте ошибки в результате JSON.</p>"
    return (
        '<div style="overflow:auto"><table style="width:100%" cellpadding="8">'
        "<thead><tr><th>Поле</th><th>Значение</th><th>Уверенность</th>"
        "<th>Основание</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def render_citations(result: AskResult) -> str:
    """Показать цитаты как текст: модель и договор не могут внедрить HTML."""
    if not result.citations:
        return "<p>Цитат нет. " + html.escape(result.reason or "Ответ не найден.") + "</p>"
    return "".join(
        f"<section><h3>[{c.n}] {html.escape(c.document)}</h3>"
        f"<p>{html.escape(c.path)} · {html.escape(c.label)}</p>"
        f"<blockquote>{html.escape(c.quote)}</blockquote></section>"
        for c in result.citations
    )


class Demo:
    """Один последовательный конвейер: извлечение и RAG делят GPU."""

    def __init__(self, samples: list[Path], root: Path = ROOT):
        self.root = root
        # Разрешённые байты известны из генератора, а не из имени загрузки/галочки.
        self.samples = {
            hashlib.sha256(path.read_bytes()).hexdigest(): path.read_bytes() for path in samples
        }
        self.config = load_config(Path("configs/extract.yaml"))
        self.rag_config = load_rag_config()
        self.rag_config.corpus_dir = root / "rag/corpus"
        self.rag_config.registry_csv = root / "rag/registry.csv"
        self.rag_config.index_dir = root / "rag_index"
        self.rag: RagPipeline | None = None
        self.corpus_digest: str | None = None
        self.lock = threading.Lock()

    def process(self, filename: str | None) -> tuple[str, dict, str | None]:
        if not filename:
            raise ValueError("Сначала загрузите синтетический пример из списка ниже.")
        path = Path(filename)
        if path.stat().st_size > MAX_BYTES:
            raise ValueError("Файл больше 20 МиБ.")
        content = path.read_bytes()
        if content != self.samples.get(hashlib.sha256(content).hexdigest()):
            raise ValueError("Разрешены только неизменённые синтетические примеры этой витрины.")
        # Конвейер читает проверенную копию, не изменяемый путь загрузки.
        with self.lock:
            with tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp) / ("synthetic" + path.suffix.lower())
                source.write_bytes(content)
                result = extract([source], config=self.config)
            payload = result.model_dump(mode="json")
            payload["meta"]["source"] = ["synthetic" + path.suffix.lower()]
            output = self.root / "result.json"
            output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            status = result.postprocess.status_ru if result.postprocess else "документ не собран"
            return f"<p>{html.escape(status)}</p>" + render_fields(result), payload, str(output)

    def prepare_rag(self) -> str:
        from docai.rag.corpus import build_corpus, doc_path, write_corpus
        from docai.rag.index import build_index, corpus_sha256
        from docai.rag.models import Qwen3Embedder

        with self.lock:
            corpus = build_corpus(n_contracts=10, n_registry=30, seed=2026)
            write_corpus(corpus, self.root / "rag", [])
            expected = {doc_path(doc).removeprefix("corpus/") for doc in corpus.documents}
            actual = {
                p.relative_to(self.rag_config.corpus_dir).as_posix()
                for p in self.rag_config.corpus_dir.rglob("*.md")
            }
            if expected != actual:
                raise ValueError(
                    "В корпусе демо есть посторонние файлы. Используйте чистую data/demo."
                )
            build_index(self.rag_config, lambda: Qwen3Embedder(self.rag_config.embedding))
            self.rag = RagPipeline(self.rag_config)
            self.corpus_digest = corpus_sha256(self.rag_config.corpus_dir)
        return "Синтетические договоры готовы. Можно задать вопрос."

    def ask(self, question: str) -> tuple[str, str, dict]:
        if not question.strip():
            raise ValueError("Введите вопрос.")
        with self.lock:
            if self.rag is None:
                raise ValueError("Сначала нажмите «Подготовить синтетические договоры».")
            if self.corpus_digest is not None:
                from docai.rag.index import corpus_sha256

                if corpus_sha256(self.rag_config.corpus_dir) != self.corpus_digest:
                    raise ValueError("Синтетический корпус изменён. Подготовьте его заново.")
            result = self.rag.ask(question)
        return result.answer, render_citations(result), result.model_dump(mode="json")


def create_app(demo: Demo, samples: list[Path]):
    # Телеметрия отключена до импорта и создания компонентов.
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["ANONYMIZED_TELEMETRY"] = "False"
    import gradio as gr

    def guarded(function):
        def call(*args):
            try:
                return function(*args)
            except Exception as exc:
                raise gr.Error(str(exc)) from exc

        return call

    with gr.Blocks(title="docai-1c · синтетическое демо", analytics_enabled=False) as app:
        gr.Markdown(
            "# docai-1c\nЛокальное извлечение реквизитов и поиск по договорам без 1С. "
            "**Только синтетические примеры.**"
        )
        with gr.Tab("Документ → поля → JSON"):
            gr.Markdown(
                "Скачайте пример ниже и загрузите его или нажмите на строку примера. "
                "XML работает без модели; PDF и скан требуют Ollama. "
                "Уверенность — оценка правил постобработки, а не гарантия. "
                "Зелёный ≥80%, жёлтый ≥50%, красный <50%; проверяйте реквизиты."
            )
            gr.Files(
                value=[str(p) for p in samples], label="Синтетические исходники", interactive=False
            )
            upload = gr.File(
                label="Загрузить пример", file_types=[".pdf", ".png", ".xml"], type="filepath"
            )
            gr.Examples([[str(p)] for p in samples], inputs=upload)
            button = gr.Button("Извлечь поля", variant="primary")
            fields = gr.HTML(label="Поля и уверенность")
            payload = gr.JSON(label="Результат конвейера")
            download = gr.File(label="Скачать JSON", interactive=False)
            button.click(guarded(demo.process), upload, [fields, payload, download])
        with gr.Tab("Спросить про договоры"):
            gr.Markdown(
                "Отдельный синтетический корпус: 10 договоров, доп. соглашения и "
                "регламенты. Перед первым вопросом подготовьте индекс: CPU, "
                "несколько минут; веса эмбеддингов и реранкера скачиваются один раз. "
                "Ответ требует Ollama. Цитаты показываются целиком с пунктом и файлом."
            )
            prepare = gr.Button("Подготовить синтетические договоры")
            status = gr.Textbox(label="Состояние индекса", interactive=False)
            prepare.click(guarded(demo.prepare_rag), outputs=status)
            question = gr.Textbox(
                label="Ваш вопрос",
                placeholder="До какого числа вносится арендная плата по договору № Д-8637?",
            )
            gr.Examples(
                [
                    ["До какого числа вносится арендная плата по договору № Д-8637?"],
                    ["Какой любимый цвет директора?"],
                ],
                inputs=question,
            )
            ask = gr.Button("Спросить", variant="primary")
            answer = gr.Textbox(label="Ответ", interactive=False)
            citations = gr.HTML(label="Источники")
            raw = gr.JSON(label="JSON ответа")
            ask.click(guarded(demo.ask), question, [answer, citations, raw])
    return app.queue(default_concurrency_limit=1, max_size=8)


def demo_command(
    port: Annotated[int, typer.Option(min=1024, max=65535)] = 7861,
    no_browser: Annotated[bool, typer.Option("--no-browser")] = False,
) -> None:
    """Открыть локальную витрину на синтетике (без 1С)."""
    samples = prepare_samples()
    app = create_app(Demo(samples), samples)
    app.launch(
        server_name="127.0.0.1",
        server_port=port,
        share=False,
        inbrowser=not no_browser,
        max_file_size=MAX_BYTES,
    )
