"""P22: оценка моделей на общей test-выборке, auto как в P11 и промпты P13."""

import argparse
import json
import runpy
import time
import urllib.request
from pathlib import Path

from docai.eval.config import load_eval_config
from docai.eval.predict import run_predictions
from docai.eval.report import write_report
from docai.eval.run import evaluate
from docai.eval.sample import select_items

MODELS = ("base_2b_q8", "ft_2b_q8", "base_08b_q8", "ft_08b_q8")
STATE = runpy.run_path(str(Path(__file__).with_name("p22_state.py")))


def check_pause():
    if STATE["pause_requested"]():
        raise SystemExit(STATE["PAUSE_EXIT"])


def bind_models(path, inventory):
    """Один тег Ollama нельзя незаметно заменить другими весами между запусками."""
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for name, value in inventory.items():
        if name in old and old[name]["digest"] != value["digest"]:
            raise ValueError(f"Изменились веса {name}: нужен новый эксперимент и кэш")
    path.write_text(json.dumps(old | inventory, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--pilot", type=int, default=0, help="Первые N документов общей выборки")
    args = parser.parse_args()
    check_pause()
    # Ожидание зарядки тоже должно прерываться по запросу паузы.
    from docai.eval import power

    def sleep_with_pause(seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            check_pause()
            time.sleep(min(1, end - time.monotonic()))

    power._sleep = sleep_with_pause
    selected = []
    for name in args.models:
        cfg = load_eval_config(Path(f"configs/eval/p22_{name}.yaml"))
        items = select_items(cfg)
        ids = [item.item_id for item in items]
        if selected and ids != selected:
            raise ValueError("Выборки моделей различаются: парное сравнение невозможно")
        selected = ids
    out = Path("reports/2026-11-28_p22_comparison")
    out.mkdir(parents=True, exist_ok=True)
    (out / "test_ids.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open("http://127.0.0.1:11434/api/tags", timeout=15) as response:
        tags = json.load(response)["models"]
    inventory = {}
    for name in args.models:
        cfg = load_eval_config(Path(f"configs/eval/p22_{name}.yaml"))
        tag = cfg.extract.model
        entry = next((m for m in tags if m["name"] in (tag, tag + ":latest")), None)
        if entry is None:
            raise ValueError(f"Модель ещё не установлена: {tag}")
        inventory[name] = {k: entry[k] for k in ("name", "digest", "size", "details")}
    bind_models(out / "model_inventory.json", inventory)
    for name in args.models:
        cfg = load_eval_config(Path(f"configs/eval/p22_{name}.yaml"))
        with opener.open("http://127.0.0.1:11434/api/ps", timeout=15) as response:
            loaded = json.load(response)["models"]
        for model in loaded:
            request = urllib.request.Request(
                "http://127.0.0.1:11434/api/generate",
                data=json.dumps({"model": model["name"], "keep_alive": 0}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with opener.open(request, timeout=120) as response:
                response.read()
        started = time.monotonic()

        def progress(i, n, item, pred, cached, name=name):
            state = "кэш" if cached else f"{pred.wall_s:.1f} с"
            print(f"{name} [{i}/{n}] {item.item_id}: {state}", flush=True)
            # В P11 прогресс вызывается после атомарного сохранения ответа в кэш.
            check_pause()

        if args.pilot:
            items = select_items(cfg)[: args.pilot]
            predictions = run_predictions(
                items,
                cfg.extract.build(),
                cfg.extract.mode,
                cfg.cache_dir,
                progress=progress,
                power_guard=True,
                notice=print,
            )
            result = {
                "model": cfg.extract.model,
                "documents": len(items),
                "full_documents": len(selected),
                "wall_s": round(time.monotonic() - started, 3),
                "predictions": [
                    {"id": p.item_id, "seconds": p.wall_s, "exception": p.exception}
                    for p in predictions.values()
                ],
            }
            (out / f"pilot_{name}.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            if any(p.exception for p in predictions.values()):
                raise RuntimeError("Пробный прогон дал исключение; полный прогон не запущен")
        else:
            result, _, records = evaluate(cfg, progress=progress, notice=print)
            target = write_report(result, records, cfg)
            print(f"Отчёт: {target}", flush=True)


if __name__ == "__main__":
    main()
