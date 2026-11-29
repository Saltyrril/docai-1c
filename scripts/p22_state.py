"""Состояние P22: атомарная запись, завершённые стадии и целые чекпоинты."""

import hashlib
import json
import os
import time
from pathlib import Path

PAUSE_EXIT = 75


class Paused(BaseException):
    """Штатная пауза, которая не должна превращаться в ошибку обучения."""


def pause_requested():
    value = os.environ.get("P22_PAUSE_FILE")
    return bool(value and Path(value).exists())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    for attempt in range(40):
        try:
            os.replace(temporary, path)
            break
        except PermissionError:
            if attempt == 39:
                raise
            # Просмотр файла в Windows может кратко запретить его переименование.
            time.sleep(0.05)


class StageLedger:
    def __init__(self, path, plan):
        self.path = Path(path)
        self.plan = plan
        self.data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

    def signature(self, command):
        return hashlib.sha256(json.dumps([self.plan, command], sort_keys=True).encode()).hexdigest()

    def done(self, stage, command):
        record = self.data.get("completed", {}).get(stage)
        return bool(record and record["signature"] == self.signature(command))

    def interrupted(self, stage):
        return self.data.get("active", {}).get("stage") == stage or stage in self.data.get(
            "incomplete", []
        )

    def start(self, stage, command):
        previous = self.data.get("active", {}).get("stage")
        if previous and previous != stage:
            self.data["incomplete"] = sorted(set(self.data.get("incomplete", [])) | {previous})
        self.data["active"] = {"stage": stage, "signature": self.signature(command)}
        atomic_json(self.path, self.data)

    def finish(self, stage, command):
        self.data.setdefault("completed", {})[stage] = {"signature": self.signature(command)}
        self.data["incomplete"] = [s for s in self.data.get("incomplete", []) if s != stage]
        self.data.pop("active", None)
        atomic_json(self.path, self.data)


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def seal_checkpoint(path):
    """Метка создаётся только после полного сохранения состояния Trainer."""
    path = Path(path)
    state = json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))
    required = ("optimizer.pt", "scheduler.pt", "rng_state.pth", "adapter_model.safetensors")
    if any(not (path / name).is_file() for name in required):
        raise ValueError("Чекпоинт не содержит оптимизатор, RNG или адаптер")
    files = {
        p.name: file_hash(p)
        for p in path.iterdir()
        if p.is_file() and not p.name.startswith("p22_complete.")
    }
    atomic_json(path / "p22_complete.json", {"step": state["global_step"], "files": files})


def last_complete_checkpoint(directory):
    """Недописанный новый чекпоинт пропускается в пользу предыдущего целого."""
    directory = Path(directory)
    candidates = sorted(
        (p for p in directory.glob("checkpoint-*") if p.name.removeprefix("checkpoint-").isdigit()),
        key=lambda p: int(p.name.removeprefix("checkpoint-")),
        reverse=True,
    )
    for path in candidates:
        try:
            marker = json.loads((path / "p22_complete.json").read_text(encoding="utf-8"))
            if marker["step"] != int(path.name.removeprefix("checkpoint-")):
                continue
            if marker["files"] and all(
                file_hash(path / n) == h for n, h in marker["files"].items()
            ):
                return str(path)
        except (OSError, ValueError, KeyError):
            continue
    return None
