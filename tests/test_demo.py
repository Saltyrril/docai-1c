"""Витрина P23: синтетика, реальный XML-путь, заглушки LLM и безопасный вывод."""

import json
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from docai.cli import app
from docai.demo import Demo, create_app, prepare_samples, render_citations, render_fields
from docai.extract.ollama import ChatResult
from docai.extract.result import ExtractionResult, Meta
from docai.postprocess.models import DocStatus, FieldConfidence, PostprocessReport
from docai.rag.pipeline import AskResult, CitationOut


@pytest.fixture(scope="module")
def samples(tmp_path_factory):
    return prepare_samples(tmp_path_factory.mktemp("demo"))


def test_real_xml_and_download(samples, tmp_path):
    demo = Demo(samples, tmp_path)
    fields, payload, download = demo.process(str(samples[0]))
    assert payload["valid"]
    assert payload["meta"]["route"] == "xml"
    assert payload["postprocess"]["fields"]
    assert "<table" in fields
    assert json.loads(tmp_path.joinpath("result.json").read_text(encoding="utf-8")) == payload
    assert download


@pytest.mark.parametrize("name", ["real.xml", "real.pdf", "synthetic_scan.png"])
def test_reject_foreign_bytes_even_if_renamed(samples, tmp_path, name):
    foreign = tmp_path / name
    foreign.write_bytes(b"private data")
    demo = Demo(samples, tmp_path)
    with pytest.raises(ValueError, match="синтетические"):
        demo.process(str(foreign))
    with pytest.raises(ValueError, match="Сначала"):
        demo.process(None)
    assert not (tmp_path / "result.json").exists()


@pytest.mark.parametrize("index,route", [(1, "text"), (2, "vision")])
def test_pdf_and_scan_use_pipeline_with_stub_model(samples, tmp_path, monkeypatch, index, route):
    from docai.extract import pipeline
    from test_extract import draft_data

    chat = Mock(
        return_value=ChatResult(
            content=json.dumps(draft_data()),
            prompt_tokens=1,
            completion_tokens=1,
            done_reason="stop",
            total_s=0.1,
            load_s=0,
            prompt_eval_s=0,
            eval_s=0.1,
        )
    )
    monkeypatch.setattr(pipeline, "chat", chat)
    demo = Demo(samples, tmp_path)
    _, result, _ = demo.process(str(samples[index]))
    assert chat.called
    assert result["valid"]
    assert result["meta"]["route"] == route


def test_confidence_escaping_and_all_colors():
    result = ExtractionResult(
        document=None,
        valid=False,
        meta=Meta(docai_version="test", started_at="", source=[], mode="auto"),
        postprocess=PostprocessReport(
            status=DocStatus.REVIEW,
            status_ru="проверить",
            fields=[
                FieldConfidence(field="<script>", value="<img onerror=alert(1)>", confidence=c)
                for c in [0.95, 0.6, 0.2]
            ],
        ),
    )
    output = render_fields(result)
    assert "<script>" not in output
    assert "<img" not in output
    assert all(color in output for color in ["#dcfce7", "#fef3c7", "#fee2e2"])


def test_rag_answer_citations_and_missing_index(samples, tmp_path):
    demo = Demo(samples, tmp_path)
    with pytest.raises(ValueError, match="вопрос"):
        demo.ask(" ")
    with pytest.raises(ValueError, match="Подготовить"):
        demo.ask("Какой срок оплаты?")
    result = AskResult(
        question="срок?",
        route="rag",
        found=True,
        answer="30 дней [1]",
        model="stub",
        citations=[
            CitationOut(
                n=1,
                fragment_id="K-0001#2.2",
                doc_id="K-0001",
                label="2.2",
                document="Договор",
                quote="<script>30 дней</script>",
                start=0,
                end=30,
                path="contracts/K-0001.md",
            )
        ],
    )
    demo.rag = Mock(ask=Mock(return_value=result))
    answer, citations, raw = demo.ask("срок?")
    assert answer == "30 дней [1]"
    assert "contracts/K-0001.md" in citations
    assert "&lt;script&gt;" in citations
    assert "<script>" not in citations
    assert raw["citations"][0]["label"] == "2.2"
    result.citations = []
    result.found = False
    assert "Цитат нет" in render_citations(result)


def test_gradio_app_and_cli(samples, tmp_path):
    ui = create_app(Demo(samples, tmp_path), samples)
    labels = [c["props"].get("label") for c in ui.config["components"]]
    assert "Спросить про договоры" in labels
    assert "Документ → поля → JSON" in labels
    assert CliRunner().invoke(app, ["demo", "--help"]).exit_code == 0


def test_rag_only_generated_corpus_and_change_detection(samples, tmp_path, monkeypatch):
    from docai import demo as module
    from docai.rag import index

    indexer = Mock()
    monkeypatch.setattr(index, "build_index", indexer)
    pipeline = Mock(
        ask=Mock(
            return_value=AskResult(
                question="срок?", route="rag", found=False, answer="Не найдено", model="stub"
            )
        )
    )
    monkeypatch.setattr(module, "RagPipeline", Mock(return_value=pipeline))
    demo = Demo(samples, tmp_path)
    assert "готовы" in demo.prepare_rag()
    assert indexer.called
    assert demo.ask("срок?")[0] == "Не найдено"
    foreign = demo.rag_config.corpus_dir / "foreign.md"
    foreign.write_text("Посторонний текст", encoding="utf-8")
    with pytest.raises(ValueError, match="изменён"):
        demo.ask("срок?")
    indexer.reset_mock()
    with pytest.raises(ValueError, match="посторонние"):
        demo.prepare_rag()
    assert not indexer.called
