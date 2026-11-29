"""Последовательный долгий прогон P22 с журналом стадий и остановкой при ошибке."""

import argparse
import contextlib
import hashlib
import json
import os
import runpy
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/2026-11-28_p22_comparison"
LOGS = ROOT / "build/p22-job"
TRAIN_PYTHON = ROOT / "build/p22-train/Scripts/python.exe"
PAUSE_FILE = LOGS / "pause.request"
STATE = runpy.run_path(str(Path(__file__).with_name("p22_state.py")))
LEDGER = None


def stop_child(process):
    """Останавливаем только дерево дочерней команды текущего прогона."""
    if process.poll() is None:
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        process.wait()


def status(stage, state="running", **details):
    value = {
        "stage": stage,
        "state": state,
        "pid": os.getpid(),
        "updated_at": datetime.now().astimezone().isoformat(),
        **details,
    }
    target = OUT / "job_status.json"
    try:
        STATE["atomic_json"](target, value)
    except OSError as exc:
        # Файл статуса информационный: его блокировка не должна обрывать расчёт.
        print(f"Не удалось обновить файл статуса: {exc}", flush=True)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def run(stage, command, env=None, allowed_codes=(0,)):
    if PAUSE_FILE.exists():
        raise STATE["Paused"]()
    if LEDGER is not None and LEDGER.done(stage, command):
        print(f"Стадия {stage} уже завершена — пропускаю.", flush=True)
        return
    interrupted = LEDGER is not None and LEDGER.interrupted(stage)
    if LEDGER is not None:
        LEDGER.start(stage, command)
    status(stage, log=f"build/p22-job/{stage}.log")
    child_env = dict(env or os.environ)
    ready = LOGS / f"{stage}.ready"
    ready.unlink(missing_ok=True)
    child_env.update(P22_PAUSE_FILE=str(PAUSE_FILE), P22_TRAINING_READY=str(ready))
    actual = [*command, "--reinstall"] if interrupted and stage.startswith("install_") else command
    with (LOGS / f"{stage}.log").open("a", encoding="utf-8") as log:
        process = subprocess.Popen(
            actual,
            cwd=ROOT,
            env=child_env,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        heartbeat = time.monotonic()
        try:
            while True:
                cooperative = stage in {"download_torch", "evaluate"} or (
                    stage in {"train", "train_pilot"} and ready.exists()
                )
                if PAUSE_FILE.exists() and not cooperative:
                    stop_child(process)
                    raise STATE["Paused"]()
                try:
                    code = process.wait(timeout=1)
                    break
                except subprocess.TimeoutExpired:
                    pass
                if time.monotonic() - heartbeat < 15:
                    continue
                heartbeat = time.monotonic()
                with (LOGS / f"{stage}.log").open("rb") as source:
                    source.seek(0, 2)
                    source.seek(max(0, source.tell() - 4096))
                    tail = source.read().decode("utf-8", errors="replace").splitlines()
                status(
                    stage,
                    state="pausing" if PAUSE_FILE.exists() else "running",
                    log=f"build/p22-job/{stage}.log",
                    progress=tail[-1][-300:] if tail else "",
                )
        except KeyboardInterrupt:
            PAUSE_FILE.touch()
            stop_child(process)
            raise STATE["Paused"]() from None
        except Exception:
            stop_child(process)
            raise
        if code == STATE["PAUSE_EXIT"]:
            PAUSE_FILE.touch()
            raise STATE["Paused"]()
        if code not in allowed_codes:
            raise subprocess.CalledProcessError(code, command)
        if LEDGER is not None:
            LEDGER.finish(stage, command)
        if PAUSE_FILE.exists():
            raise STATE["Paused"]()


def unload_ollama():
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open("http://127.0.0.1:11434/api/ps", timeout=15) as response:
        models = json.load(response)["models"]
    for model in models:
        data = json.dumps({"model": model["name"], "keep_alive": 0}).encode()
        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/generate",
            data=data,
            headers={"Content-Type": "application/json"},
        )
        with opener.open(req, timeout=120) as response:
            response.read()


def main():
    global LEDGER
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    inputs = [
        *sorted((ROOT / "configs/eval").glob("p22_*.yaml")),
        ROOT / "configs/finetune/p22_local_08b.yaml",
        ROOT / "configs/finetune/p22_requirements.txt",
    ]
    plan = hashlib.sha256(b"".join(p.read_bytes() for p in inputs)).hexdigest()
    LEDGER = STATE["StageLedger"](LOGS / "progress.json", plan)
    PAUSE_FILE.unlink(missing_ok=True)
    # Запрет сна действует только во время этого процесса, настройки Windows не меняются.
    import ctypes

    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    env = os.environ.copy()
    env.update(
        PYTHONUTF8="1",
        PYTHONUNBUFFERED="1",
        HTTP_PROXY="",
        HTTPS_PROXY="",
        ALL_PROXY="",
        UV_HTTP_TIMEOUT="90",
        HF_HUB_DISABLE_TELEMETRY="1",
        DO_NOT_TRACK="1",
        HF_HUB_DISABLE_XET="1",
        HF_HOME=str(ROOT / "data/models/hf_p22"),
        P22_PAUSE_FILE=str(PAUSE_FILE),
    )
    training_error = None
    try:
        try:
            helper = ROOT / "scripts/p22_download_torch.py"
            if helper.exists():
                run("download_torch", [sys.executable, str(helper)], env)
                wheel = ROOT / "build/p22-wheels/torch-2.8.0+cu126-cp312-cp312-win_amd64.whl"
                run(
                    "install_torch",
                    [
                        "uv",
                        "pip",
                        "install",
                        "--python",
                        str(TRAIN_PYTHON),
                        str(wheel),
                        "torchvision==0.23.0",
                        "--index-url",
                        "https://download.pytorch.org/whl/cu126",
                    ],
                    env,
                )
                run(
                    "install_unsloth",
                    [
                        "uv",
                        "pip",
                        "install",
                        "--python",
                        str(TRAIN_PYTHON),
                        "-r",
                        "configs/finetune/p22_requirements.txt",
                    ],
                    env,
                )
            else:
                run("setup", ["powershell", "-NoProfile", "-File", "scripts/p22_setup.ps1"], env)
            run("freeze", ["uv", "pip", "freeze", "--python", str(TRAIN_PYTHON)], env)
            freeze = (LOGS / "freeze.log").read_text(encoding="utf-8")
            packages = [line for line in freeze.splitlines() if "==" in line and " " not in line]
            (OUT / "requirements_train_freeze.txt").write_text(
                "\n".join(packages) + "\n", encoding="utf-8"
            )
            unload_ollama()
            run(
                "cuda_probe",
                [
                    str(TRAIN_PYTHON),
                    "-c",
                    "from unsloth import FastVisionModel; import torch; "
                    "assert torch.cuda.is_available(); assert torch.cuda.is_bf16_supported(); "
                    "print(torch.__version__,torch.cuda.get_device_name(0)); "
                    "x=torch.ones((16,16),device='cuda',dtype=torch.bfloat16); "
                    "assert (x@x).float().mean().item()==16; print('CUDA_BF16_OK')",
                ],
                env,
            )
            run("train_pilot", [str(TRAIN_PYTHON), "scripts/p22_train.py", "--pilot"], env)
            pilot = json.loads(
                (ROOT / "data/finetune/p22_08b/pilot.json").read_text(encoding="utf-8")
            )
            environment_path = OUT / "environment.json"
            environment = json.loads(environment_path.read_text(encoding="utf-8"))
            environment["native_training_verified"] = True
            environment["training_pilot"] = pilot
            environment_path.write_text(
                json.dumps(environment, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            run("train", [str(TRAIN_PYTHON), "scripts/p22_train.py"], env)
            for source, target in (
                ("training.json", "training_08b.json"),
                ("pilot.json", "pilot_08b.json"),
                ("selection.json", "selection_08b.json"),
            ):
                shutil.copyfile(ROOT / "data/finetune/p22_08b" / source, OUT / target)
            # CPU-окружение экспорта P21: torchao из Unsloth не нужен для слияния bf16.
            export_env = env | {"PYTHONPATH": str(ROOT / "data/finetune/local-deps")}
            run("export", [sys.executable, "scripts/p22_export.py"], export_env)
            run(
                "check_08b",
                [
                    sys.executable,
                    "-m",
                    "docai.cli",
                    "finetune",
                    "check-model",
                    "--model",
                    "docai-qwen35-08b-ft",
                    "--out",
                    str(OUT / "check_08b.json"),
                ],
                env,
                allowed_codes=(0, 1),
            )
            check = json.loads((OUT / "check_08b.json").read_text(encoding="utf-8"))
            if "vision" not in check["capabilities"] or len(check["rows"]) != 5:
                raise ValueError("Не завершена проверка установленной модели 0.8B")
            # Невалидный JSON — ошибка качества, её нельзя скрывать исключением модели из оценки.
            (OUT / "training_error.json").unlink(missing_ok=True)
            models = ["base_2b_q8", "ft_2b_q8", "base_08b_q8", "ft_08b_q8"]
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            training_error = str(exc)
            (OUT / "training_error.json").write_text(
                json.dumps(
                    {"error": training_error, "native_fallback_installed": False},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            # Неполадки обучения не мешают оценке трёх уже установленных моделей.
            models = ["base_2b_q8", "ft_2b_q8", "base_08b_q8"]
        unload_ollama()
        environment_path = OUT / "environment.json"
        environment = json.loads(environment_path.read_text(encoding="utf-8"))
        environment["evaluation_paused_for_setup"] = False
        environment_path.write_text(
            json.dumps(environment, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        run("evaluate", [sys.executable, "scripts/p22_compare.py", "--models", *models], env)
        run("report", [sys.executable, "scripts/p22_report.py"], env)
        run("pytest", ["uv", "run", "pytest"], env)
        run("ruff", ["uv", "run", "ruff", "check"], env)
        if training_error:
            status("finished_partial", state="needs_attention", training_error=training_error)
        else:
            summary = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
            if not summary["complete"]:
                raise ValueError("Итоговая таблица ещё не содержит все четыре модели")
            progress_path = ROOT / "docs/PROGRESS.md"
            text = progress_path.read_text(encoding="utf-8")
            heading = "## P22 — итоговое сравнение и локальное дообучение 0.8B (2026-11-28)"
            if heading in text:
                before, section = text.split(heading, 1)
                section = section.replace("Статус: 🔄 в работе.", "Статус: ✅ завершён.", 1)
                text = before + heading + section
            text = "".join(
                "| P22* | Итоговое сравнение и локальное дообучение 0.8B | ✅ | 2026-11-28 | "
                "Обучение и оценка четырёх моделей завершены; таблица с ДИ в отчёте P22, "
                "вывод в EXPERIMENTS.md; pytest и ruff прошли |\n"
                if line.startswith("| P22* |")
                else line
                for line in text.splitlines(keepends=True)
            )
            text += (
                "\n\n### Завершение автоматического прогона P22\n\n"
                "Нативное пробное и основное обучение 0.8B, экспорт, оценка четырёх моделей, "
                "итоговая таблица и запись в EXPERIMENTS.md завершены. "
                "Повторные pytest и ruff прошли; журналы — `build/p22-job/`. "
                "Результаты — `reports/2026-11-28_p22_comparison/`. "
                "Незакрытые пункты P8/P12/P17/P20 и ручная приёмка P14/P16 сохраняются.\n"
            )
            progress_path.write_text(text, encoding="utf-8")
            status("results_ready", state="completed", report=str(OUT / "report.md"))
    except (STATE["Paused"], KeyboardInterrupt):
        PAUSE_FILE.touch()
        with contextlib.suppress(OSError):
            unload_ollama()
        status(
            LEDGER.data.get("active", {}).get("stage", "paused"),
            state="paused",
            message="Прогресс сохранён. Можно выключать ноутбук; продолжение — с --resume.",
        )
    except Exception as exc:
        status("failed", state="failed", error=str(exc))
        raise
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


class JobLock:
    def __enter__(self):
        import msvcrt

        LOGS.mkdir(parents=True, exist_ok=True)
        self.handle = (LOGS / "job.lock").open("a+b")
        if self.handle.tell() == 0:
            self.handle.write(b"0")
            self.handle.flush()
        self.handle.seek(0)
        try:
            msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            self.handle.close()
            raise RuntimeError("Прогон P22 уже запущен") from None
        return self

    def __exit__(self, *exc):
        self.handle.close()


def job_running():
    try:
        with JobLock():
            return False
    except RuntimeError:
        return True


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--pause", action="store_true", help="Сохранить прогресс и дождаться паузы")
    group.add_argument("--resume", action="store_true", help="Продолжить сохранённый прогон")
    group.add_argument("--status", action="store_true", help="Показать текущее состояние")
    args = parser.parse_args()
    if args.status:
        target = OUT / "job_status.json"
        if not target.exists():
            print("Прогон ещё не запускался")
            return
        value = json.loads(target.read_text(encoding="utf-8"))
        if value["state"] in {"running", "pausing"} and not job_running():
            value["state"] = "interrupted"
            value["message"] = "Прогон прерван; продолжение командой --resume."
        print(json.dumps(value, ensure_ascii=False, indent=2))
        return
    if args.pause:
        LOGS.mkdir(parents=True, exist_ok=True)
        PAUSE_FILE.touch()
        print("Пауза запрошена. Жду сохранения текущего шага…", flush=True)
        while job_running():
            time.sleep(1)
        print("Прогон остановлен. Можно выключать ноутбук.", flush=True)
        return
    try:
        with JobLock():
            main()
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    cli()
