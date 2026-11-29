"""Проверка реальных конвейеров витрины на синтетике; отчёт без полей документов."""

import json
import time
from pathlib import Path

from docai.demo import ROOT, Demo, prepare_samples


def main() -> None:
    samples = prepare_samples()
    demo = Demo(samples)
    results = {}
    for sample in samples:
        start = time.perf_counter()
        _, payload, download = demo.process(str(sample))
        results[sample.name] = {
            "valid": payload["valid"],
            "route": payload["meta"]["route"],
            "seconds": round(time.perf_counter() - start, 2),
            "fields": len(payload.get("postprocess", {}).get("fields", [])),
            "download_exists": Path(download).is_file(),
        }
        print(sample.name, results[sample.name], flush=True)
    start = time.perf_counter()
    print(demo.prepare_rag(), flush=True)
    question = "До какого числа вносится арендная плата по договору № Д-8637?"
    _, _, raw = demo.ask(question)
    results["rag"] = {
        "question": question,
        "found": raw["found"],
        "citation_count": len(raw["citations"]),
        "sources": [c["fragment_id"] for c in raw["citations"]],
        "seconds_including_index": round(time.perf_counter() - start, 2),
        "corpus": str(ROOT / "rag"),
    }
    print("rag", results["rag"], flush=True)
    Path(__file__).with_name("smoke.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
