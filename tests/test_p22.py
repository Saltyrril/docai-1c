"""P22: защита от утечек и несопоставимых итоговых таблиц без GPU."""

import hashlib
import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
TRAIN = runpy.run_path(str(ROOT / "scripts/p22_train.py"))
REPORT = runpy.run_path(str(ROOT / "scripts/p22_report.py"))
COMPARE = runpy.run_path(str(ROOT / "scripts/p22_compare.py"))
EXPORT = runpy.run_path(str(ROOT / "scripts/p22_export.py"))
STATE = runpy.run_path(str(ROOT / "scripts/p22_state.py"))
DOWNLOAD = runpy.run_path(str(ROOT / "scripts/p22_download_torch.py"))
JOB = runpy.run_path(str(ROOT / "scripts/p22_job.py"))


def test_stage_ledger_skips_completed_but_resumes_interrupted_stage(tmp_path):
    path = tmp_path / "progress.json"
    ledger = STATE["StageLedger"](path, "same-plan")
    ledger.finish("download", ["download-command"])
    ledger.start("train", ["train-command"])
    resumed = STATE["StageLedger"](path, "same-plan")
    assert resumed.done("download", ["download-command"])
    assert not resumed.done("train", ["train-command"])
    assert resumed.interrupted("train")
    assert not resumed.done("download", ["changed-command"])
    assert not STATE["StageLedger"](path, "changed-plan").done("download", ["download-command"])


def test_atomic_state_keeps_previous_version_when_interrupted(tmp_path, monkeypatch):
    target = tmp_path / "progress.json"
    STATE["atomic_json"](target, {"completed": 1})

    def interrupted(*args):
        raise OSError("выключение до переименования")

    with monkeypatch.context() as patch:
        patch.setattr(STATE["atomic_json"].__globals__["os"], "replace", interrupted)
        with pytest.raises(OSError):
            STATE["atomic_json"](target, {"completed": 2})
    assert json.loads(target.read_text(encoding="utf-8")) == {"completed": 1}


def test_interrupted_install_is_not_forgotten_by_other_stages(tmp_path):
    ledger = STATE["StageLedger"](tmp_path / "progress.json", "same-plan")
    ledger.start("install_torch", ["installer"])
    ledger.start("download_torch", ["download"])
    ledger.finish("download_torch", ["download"])
    assert ledger.interrupted("install_torch")
    ledger.finish("install_torch", ["installer"])
    assert not ledger.interrupted("install_torch")


def test_atomic_write_retries_temporary_windows_file_lock(tmp_path, monkeypatch):
    globals_ = STATE["atomic_json"].__globals__
    original = globals_["os"].replace
    attempts = []

    def busy_once(source, destination):
        attempts.append(1)
        if len(attempts) == 1:
            raise PermissionError("файл просматривается")
        original(source, destination)

    monkeypatch.setattr(globals_["os"], "replace", busy_once)
    target = tmp_path / "status.json"
    STATE["atomic_json"](target, {"state": "running"})
    assert len(attempts) == 2
    assert json.loads(target.read_text(encoding="utf-8"))["state"] == "running"


def test_status_file_failure_does_not_interrupt_work(tmp_path, monkeypatch):
    globals_ = JOB["status"].__globals__

    def locked(*args):
        raise PermissionError("файл заблокирован")

    monkeypatch.setitem(globals_, "OUT", tmp_path)
    monkeypatch.setitem(globals_["STATE"], "atomic_json", locked)
    JOB["status"]("evaluate", progress="61/148")


def checkpoint(directory, step, sealed=True):
    path = directory / f"checkpoint-{step}"
    path.mkdir()
    for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth", "adapter_model.safetensors"):
        (path / name).write_bytes(f"{name}-{step}".encode())
    (path / "trainer_state.json").write_text(json.dumps({"global_step": step}), encoding="utf-8")
    if sealed:
        STATE["seal_checkpoint"](path)
    return path


def test_resume_ignores_partial_and_corrupted_checkpoints(tmp_path):
    first = checkpoint(tmp_path, 1)
    second = checkpoint(tmp_path, 2)
    checkpoint(tmp_path, 3, sealed=False)
    (tmp_path / "checkpoint-incomplete").mkdir()
    assert STATE["last_complete_checkpoint"](tmp_path) == str(second)
    (second / "optimizer.pt").write_bytes("обрыв записи".encode())
    assert STATE["last_complete_checkpoint"](tmp_path) == str(first)


def test_download_pause_preserves_blocks_and_does_not_fetch_them_again(tmp_path, monkeypatch):
    flag = tmp_path / "pause"
    monkeypatch.setenv("P22_PAUSE_FILE", str(flag))
    payload = b"abcdefghijkl"
    digest = hashlib.sha256(payload).hexdigest()
    calls = []

    def fetch(start, end):
        calls.append(start)
        if start == 0:
            flag.touch()
        return payload[start : end + 1]

    target = tmp_path / "torch.whl"
    with pytest.raises(DOWNLOAD["STATE"]["Paused"]):
        DOWNLOAD["download"](target, len(payload), digest, fetch, chunk_bytes=3, workers=1)
    assert calls == [0]
    flag.unlink()
    DOWNLOAD["download"](target, len(payload), digest, fetch, chunk_bytes=3, workers=1)
    assert calls == [0, 3, 6, 9]
    assert target.read_bytes() == payload


def test_child_pause_does_not_mark_stage_completed(tmp_path, monkeypatch):
    globals_ = JOB["run"].__globals__
    ledger = STATE["StageLedger"](tmp_path / "progress.json", "p22")
    monkeypatch.setitem(globals_, "LOGS", tmp_path)
    monkeypatch.setitem(globals_, "PAUSE_FILE", tmp_path / "pause")
    monkeypatch.setitem(globals_, "LEDGER", ledger)
    monkeypatch.setitem(globals_, "status", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        globals_["subprocess"], "Popen", lambda *a, **k: SimpleNamespace(wait=lambda **kwargs: 75)
    )
    with pytest.raises(JOB["STATE"]["Paused"]):
        JOB["run"]("train", ["fake-trainer"])
    assert not ledger.done("train", ["fake-trainer"])
    assert ledger.interrupted("train")


def test_download_repairs_falsely_completed_empty_block(tmp_path):
    payload = b"abcdefgh"
    target = tmp_path / "torch.whl"
    target.write_bytes(b"ab\0\0efgh")
    digest = hashlib.sha256(payload).hexdigest()
    STATE["atomic_json"](
        target.with_suffix(".chunks.json"),
        {"sha256": digest, "done": [0, 1, 2, 3], "chunk_bytes": 2},
    )
    requested = []

    def fetch(start, end):
        requested.append(start)
        return payload[start : end + 1]

    DOWNLOAD["download"](target, len(payload), digest, fetch, chunk_bytes=2, workers=1)
    assert requested == [2]
    assert target.read_bytes() == payload
    assert (
        json.loads(target.with_suffix(".verified.json").read_text(encoding="utf-8"))["sha256"]
        == digest
    )


def test_completed_stage_is_not_started_again(tmp_path, monkeypatch):
    globals_ = JOB["run"].__globals__
    ledger = STATE["StageLedger"](tmp_path / "progress.json", "p22")
    ledger.finish("train", ["fake-trainer"])
    monkeypatch.setitem(globals_, "PAUSE_FILE", tmp_path / "pause")
    monkeypatch.setitem(globals_, "LEDGER", ledger)

    def forbidden(*args, **kwargs):
        pytest.fail("Завершённая стадия запущена повторно")

    monkeypatch.setattr(globals_["subprocess"], "Popen", forbidden)
    JOB["run"]("train", ["fake-trainer"])


def test_pause_does_not_fall_through_to_evaluation(tmp_path, monkeypatch):
    import ctypes

    globals_ = JOB["main"].__globals__
    monkeypatch.chdir(ROOT)
    for name in ("p22_local_08b.yaml", "p22_requirements.txt"):
        path = tmp_path / "configs/finetune" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
    helper = tmp_path / "scripts/p22_download_torch.py"
    helper.parent.mkdir()
    helper.touch()
    out, logs = tmp_path / "reports", tmp_path / "logs"
    for key, value in (
        ("ROOT", tmp_path),
        ("OUT", out),
        ("LOGS", logs),
        ("PAUSE_FILE", logs / "pause"),
    ):
        monkeypatch.setitem(globals_, key, value)
    monkeypatch.setitem(globals_, "unload_ollama", lambda: None)
    monkeypatch.setattr(
        ctypes,
        "windll",
        SimpleNamespace(kernel32=SimpleNamespace(SetThreadExecutionState=lambda *args: 1)),
        raising=False,
    )
    stages = []

    def pause(stage, command, *args, **kwargs):
        stages.append(stage)
        globals_["LEDGER"].start(stage, command)
        raise globals_["STATE"]["Paused"]()

    monkeypatch.setitem(globals_, "run", pause)
    JOB["main"]()
    assert stages == ["download_torch"]
    assert json.loads((out / "job_status.json").read_text(encoding="utf-8"))["state"] == "paused"
    assert not (out / "training_error.json").exists()


def test_export_rejects_modified_converter_snapshot(tmp_path):
    source = tmp_path / "convert.py"
    data = b"original"
    source.write_bytes(data)
    digest = hashlib.sha1(b"blob 8\0" + data).hexdigest()
    (tmp_path / "p21-git-blobs.json").write_text(
        json.dumps({"commit": "pinned", "files": {"convert.py": digest}}), encoding="utf-8"
    )
    assert EXPORT["verify_converter"](tmp_path, "pinned") == "pinned"
    source.write_bytes(b"modified")
    with pytest.raises(ValueError, match="Повреждён"):
        EXPORT["verify_converter"](tmp_path, "pinned")


def test_model_tag_cannot_silently_change_weights(tmp_path):
    path = tmp_path / "inventory.json"
    COMPARE["bind_models"](path, {"base": {"digest": "sha256:old"}})
    with pytest.raises(ValueError, match="Изменились веса"):
        COMPARE["bind_models"](path, {"base": {"digest": "sha256:new"}})
    assert json.loads(path.read_text(encoding="utf-8"))["base"]["digest"] == "sha256:old"


def test_subset_is_balanced_reproducible_and_does_not_change_source():
    rows = [
        {"id": f"{kind}_{i}", "meta": {"kind": kind}}
        for kind in ("text", "clean", "scan", "photo")
        for i in range(10)
    ]
    selected = TRAIN["balanced_subset"](rows, 16, 42)
    assert selected == TRAIN["balanced_subset"](list(reversed(rows)), 16, 42)
    assert len({r["id"] for r in selected}) == 16
    assert all(
        sum(r["meta"]["kind"] == k for r in selected) == 4
        for k in ("text", "clean", "scan", "photo")
    )
    assert rows[0]["id"] == "text_0"


def test_training_rejects_test_in_train(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps({"id": "bad", "meta": {"split": "test"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Неверная часть"):
        TRAIN["read_rows"](path, "train")


@pytest.mark.parametrize(
    "documents", [[], [{"item_id": "b"}], [{"item_id": "a"}, {"item_id": "a"}]]
)
def test_summary_rejects_incomplete_or_mismatched_samples(documents):
    with pytest.raises(ValueError, match="Неполный"):
        REPORT["verify_reports"]([{"documents": documents}], ["a"])


def test_summary_rejects_environment_failure():
    with pytest.raises(ValueError, match="исключения"):
        REPORT["verify_reports"](
            [{"documents": [{"item_id": "a", "exception": "connection refused"}]}], ["a"]
        )


def test_vram_interval_reports_observed_peak_separately():
    result = REPORT["vram_interval"]([{"peak_vram_mib": 1024}, {"peak_vram_mib": 3072}])
    assert result["value"] == 2
    assert result["low"] == 1
    assert result["high"] == 3
    assert result["max"] == 3


def test_vram_missing_measurement_keeps_available_values_and_shows_coverage():
    result = REPORT["vram_interval"]([{"peak_vram_mib": None}, {"peak_vram_mib": 2048}])
    assert result["value"] == result["max"] == 2
    assert result["measured"] == 1
    assert result["total"] == 2


def test_configs_use_same_held_out_test_and_prompt():
    from docai.eval.config import load_eval_config

    configs = [load_eval_config(ROOT / f"configs/eval/p22_{key}.yaml") for key in REPORT["MODELS"]]
    assert all(c.data == configs[0].data for c in configs)
    assert configs[0].data.split == "test"
    assert configs[0].data.exclude_ids_file.name == "p13_test_seen_ids.txt"
    assert all(c.extract.text_prompt == "text_v3" for c in configs)
    assert all(c.extract.mode.value == "auto" for c in configs)
    assert all(set(c.data.levels) == {"clean", "scan", "photo"} for c in configs)
    assert len({c.cache_dir for c in configs}) == 4
