"""P22: сводка только по полным отчётам на одной и той же выборке."""

import json
from pathlib import Path

import numpy as np

from docai.eval.config import EvalConfig
from docai.eval.predict import is_model_failure
from docai.eval.run import compare_runs
from docai.eval.stats import resample_weights

ROOT = Path("reports")
OUT = ROOT / "2026-11-28_p22_comparison"
MODELS = ("base_2b_q8", "ft_2b_q8", "base_08b_q8", "ft_08b_q8")


def verify_reports(reports, expected_ids):
    expected = set(expected_ids)
    if len(expected) != len(expected_ids) or not expected:
        raise ValueError("Пустая выборка или повторяющиеся id")
    reference = None
    for report in reports:
        documents = report["documents"]
        ids = [doc["item_id"] for doc in documents]
        if len(ids) != len(expected) or set(ids) != expected:
            raise ValueError("Неполный отчёт или разные документы: сводка запрещена")
        if any(d.get("exception") and not is_model_failure(d["exception"]) for d in documents):
            raise ValueError("Есть исключения окружения: сначала завершите прогон")
        # Одинаковый промпт, путь и выборка; модель — единственное различие.
        if report["extract_config"]["text_prompt"] != "text_v3":
            raise ValueError("Для P22 нужен зафиксированный text_v3 из P13")
        settings = {k: v for k, v in report["extract_config"].items() if k != "model"}
        if reference is not None and settings != reference:
            raise ValueError("Разные параметры извлечения: эффект модели смешан с настройками")
        reference = settings


def vram_interval(documents, seed=2026):
    """Средний максимум по документу и его ДИ; абсолютный максимум — отдельно."""
    values = [d["peak_vram_mib"] for d in documents if d["peak_vram_mib"] is not None]
    if not values:
        return None
    x = np.asarray(values, dtype=float) / 1024
    weights = resample_weights(len(x), 2000, seed)
    low, high = np.quantile(weights @ x / len(x), [0.025, 0.975])
    return {
        "value": float(x.mean()),
        "low": float(low),
        "high": float(high),
        "max": float(x.max()),
        "measured": len(values),
        "total": len(documents),
    }


def fmt(value, percent=False):
    if value is None or value["value"] is None:
        return "—"
    scale = 100 if percent else 1
    return f"{value['value'] * scale:.2f} [{value['low'] * scale:.2f}; {value['high'] * scale:.2f}]"


def main():
    expected = json.loads((OUT / "test_ids.json").read_text(encoding="utf-8"))
    reports, available = [], []
    for key in MODELS:
        path = ROOT / f"2026-11-28_p22_{key}/metrics.json"
        if path.exists():
            available.append(key)
            reports.append(json.loads(path.read_text(encoding="utf-8")))
    verify_reports(reports, expected)
    complete = len(available) == len(MODELS)
    rows = []
    for key, report in zip(available, reports, strict=True):
        o = report["overall"]
        rows.append(
            {
                "key": key,
                "model": report["extract_config"]["model"],
                "documents": len(report["documents"]),
                "header_accuracy": o["header_accuracy"],
                "doc_ok": o["doc_ok"],
                "rows_f1": o["rows_f1"],
                "rows_exact_f1": o["rows_exact_f1"],
                "cells_f1": o["cells_f1"],
                "seconds_per_page": o["sec_per_page"],
                "vram_gib": vram_interval(report["documents"]),
            }
        )
    summary = {
        "complete": complete,
        "expected_documents": len(expected),
        "rows": rows,
        "missing": [key for key in MODELS if key not in available],
    }
    by_model = dict(zip(available, reports, strict=True))
    comparisons = {}
    pairs = (("base_2b_q8", "ft_2b_q8"), ("base_08b_q8", "ft_08b_q8"), ("base_2b_q8", "ft_08b_q8"))
    for a, b in pairs:
        if a in by_model and b in by_model:
            comparisons[f"{b}_minus_{a}"] = compare_runs(
                by_model[b], by_model[a], EvalConfig.model_validate(by_model[b]["config"])
            )
    summary["paired_comparisons"] = comparisons
    (OUT / "results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# P22: сравнение моделей",
        "",
        "Статус: " + ("все четыре модели оценены" if complete else "промежуточные результаты"),
        "",
        f"Общая выборка: {len(expected)} документов test; исключены анализ P13 и калибровка P9.",
        "Путь auto как в P11: clean PDF → text_v3; scan/photo → vision_v2.",
        "95% ДИ: кластерный бутстреп по документам, 2000 повторов, seed 2026.",
        "",
        "| Модель | Поля шапки, % | Без правок, % | F1 строк, % | F1 точных строк, % | "
        "с/стр | VRAM, ГиБ | Пик VRAM |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        vr = row["vram_gib"]
        peak = f"{vr['max']:.2f}" if vr else "—"
        cells = [
            row["model"],
            fmt(row["header_accuracy"], True),
            fmt(row["doc_ok"], True),
            fmt(row["rows_f1"], True),
            fmt(row["rows_exact_f1"], True),
            fmt(row["seconds_per_page"]),
            fmt(vr) + (f" ({vr['measured']}/{vr['total']})" if vr else ""),
            peak,
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "F1 строк в P11 измеряет сопоставление строк; F1 точных строк требует",
            "совпадения всех ячеек. VRAM — вся видеокарта: среднее максимумов по документам",
            "с ДИ; крайний столбец — наблюдённый абсолютный максимум без ДИ.",
            "В скобках VRAM указано число документов с замером / общее число документов.",
            "Отсутствующие замеры не заменяются нулями; пик относится к доступным измерениям.",
            "Измеряется занятая VRAM, а не доля модели, размещённая на GPU.",
            "Скорость включает загрузку модели в первом некэшированном запросе.",
            "",
            "Сравнение относится к синтетике и смеси clean/scan/photo; разбивка по пути",
            "и качеству входа есть в отдельных отчётах моделей. Реальные документы не оценены.",
            "Дизайн обучения: P21 2B — 1200 примеров (один был исключён при обучении);",
            "P22 0.8B — план 400 примеров того же SFT. У 0.8B лимит длины 3072,",
            "у 2B — 6144 токена; сравнение не изолирует влияние размера обучающей выборки.",
            "Фактические параметры и история 0.8B: training_08b.json, selection_08b.json.",
            "",
        ]
    )
    if not complete:
        lines += [
            "Не оценены: " + ", ".join(summary["missing"]),
            "Вывод об эффекте локального дообучения 0.8B пока делать нельзя.",
            "",
        ]
    conclusions = []
    for name, comparison in comparisons.items():
        estimate = comparison["metrics"]["doc_ok"]
        conclusions.append(
            f"{name}: Δ доли без правок {estimate['diff'] * 100:+.2f} п.п. "
            f"[95% ДИ {estimate['low'] * 100:+.2f}; {estimate['high'] * 100:+.2f}]."
        )
    if complete:
        estimate = comparisons["ft_08b_q8_minus_base_2b_q8"]["metrics"]["doc_ok"]
        if estimate["low"] > 0:
            conclusion = (
                "На этой выборке дообученная 0.8B превосходит базовую 2B по доле без правок."
            )
        elif estimate["high"] < 0:
            conclusion = "На этой выборке дообученная 0.8B уступает базовой 2B по доле без правок."
        else:
            conclusion = (
                "Различие дообученной 0.8B и базовой 2B по доле без правок "
                "не подтверждено: 95% ДИ разности включает ноль. Это не доказательство равенства."
            )
        conclusions += [
            conclusion,
            "Вывод ограничен данным синтетическим test и смесью clean/scan/photo.",
        ]
    if conclusions:
        lines += ["## Парные сравнения", "", *conclusions, ""]
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    if complete:
        experiments = Path("docs/EXPERIMENTS.md")
        text = experiments.read_text(encoding="utf-8")
        heading = "## P22 — итоговое сравнение моделей (2026-11-28)"
        if heading in text:
            start = text.index(heading)
            end = text.find("\n## ", start + len(heading))
            before, after = text[:start], text[end:] if end != -1 else ""
        else:
            before, after = text + "\n\n", ""
        section = heading + "\n\n" + "\n\n".join(conclusions)
        section += (
            "\n\nТаблица и машинные данные: "
            "`reports/2026-11-28_p22_comparison/report.md`, `results.json`. "
            f"Все четыре модели — Q8_0, text_v3/vision_v2; {len(expected)} общих документов, "
            "auto clean/scan/photo; исключены документы анализа P13 и калибровки P9.\n"
        )
        experiments.write_text(before + section + after, encoding="utf-8")
    print(f"Сводка: {len(rows)}/{len(MODELS)}; {OUT / 'report.md'}")


if __name__ == "__main__":
    main()
