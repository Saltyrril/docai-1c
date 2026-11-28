"""Проверки экспорта P21, не требующие Ollama и весов модели."""

import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

EXPORT = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/finetune_export_local.py")
)


def test_training_info_takes_history_and_previous_export(tmp_path):
    history = tmp_path / "log_history.json"
    history.write_text(
        json.dumps(
            [
                {"step": 1, "loss": 0.13},
                {"step": 150, "loss": 0.0044},
                {"step": 150, "eval_loss": 0.0061},
            ]
        ),
        encoding="utf-8",
    )
    previous = tmp_path / "export_info.json"
    previous.write_text(
        json.dumps(
            {"train_config": {"seed": 42}, "quick_check": [True], "versions": {"peft": "x"}}
        ),
        encoding="utf-8",
    )

    info = EXPORT["training_info"](history, previous)
    assert info["steps"] == 150
    assert info["train_loss_first_last"] == [0.13, 0.0044]
    assert info["eval_loss"] == [[150, 0.0061]]
    assert info["quick_check"] == [True]
    assert info["training_versions"] == {"peft": "x"}
    history.write_text('[{"step": 150, "loss": 0.13}]', encoding="utf-8")
    with pytest.raises(ValueError, match="история обучения"):
        EXPORT["training_info"](history, previous)


def reader(tensor_type, shape=(16, 32), blocks=24, name="weight", prefix="qwen35"):
    tensor = SimpleNamespace(name=name, shape=shape, tensor_type=SimpleNamespace(name=tensor_type))
    field = SimpleNamespace(contents=lambda: blocks)
    return SimpleNamespace(tensors=[tensor], fields={f"{prefix}.block_count": field})


def test_layout_checks_types_shapes_and_model_metadata():
    verify = EXPORT["verify_layout"]
    verify(reader("Q8_0"), reader("Q8_0"))
    verify(reader("F16"), reader("BF16"), projector=True)
    for name in ("v.patch_embd.weight", "v.patch_embd.weight.1"):
        verify(reader("F16", name=name), reader("F32", name=name), projector=True)
    with pytest.raises(ValueError, match="weight"):
        verify(reader("F16"), reader("F32"), projector=True)
    with pytest.raises(ValueError, match="weight"):
        verify(reader("F16"), reader("Q8_0"))
    with pytest.raises(ValueError, match="weight"):
        verify(reader("F16", shape=(32, 16)), reader("BF16"), projector=True)
    with pytest.raises(ValueError, match=r"qwen35\.block_count"):
        verify(reader("Q8_0", blocks=18), reader("Q8_0"))
    with pytest.raises(ValueError, match=r"clip\.block_count"):
        verify(
            reader("F16", prefix="clip"), reader("BF16", blocks=18, prefix="clip"), projector=True
        )
