"""Докачка официального PyTorch блоками с проверкой SHA-256 и штатной паузой."""

import concurrent.futures
import json
import os
import runpy
import threading
import time
import urllib.request
from pathlib import Path

STATE = runpy.run_path(str(Path(__file__).with_name("p22_state.py")))
NAME = "torch-2.8.0+cu126-cp312-cp312-win_amd64.whl"
URL = "https://download.pytorch.org/whl/cu126/torch-2.8.0%2Bcu126-cp312-cp312-win_amd64.whl"
# Хэш из официального индекса download.pytorch.org/whl/cu126/torch/, проверен 28.11.2026.
SHA256 = "f6c79eac0018f9d131479ee1b7a68edb030619a316bfbc69275043aa4f338e4c"
TOTAL = 2_915_418_348


def fetch_range(start, end):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
    with opener.open(req, timeout=25) as response:
        expected = f"bytes {start}-{end}/{TOTAL}"
        if response.status != 206 or response.headers.get("Content-Range") != expected:
            raise ValueError("Сервер вернул неверный диапазон PyTorch")
        return response.read()


def download(
    path, total, digest, fetch=fetch_range, chunk_bytes=1024**2, workers=24, _repair_attempted=False
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = path.with_suffix(".chunks.json")
    data = (
        json.loads(metadata.read_text(encoding="utf-8"))
        if metadata.exists()
        else {
            "sha256": digest,
            "done": [],
            "chunk_bytes": chunk_bytes,
        }
    )
    if data["sha256"] != digest or data.get("chunk_bytes", 1024**2) != chunk_bytes:
        raise ValueError("Изменился файл или размер блоков: старое состояние не подходит")
    if not path.exists():
        if data["done"]:
            raise ValueError("Файл загрузки удалён, но осталась карта готовых блоков")
        with path.open("wb") as handle:
            handle.truncate(total)
    if path.stat().st_size != total:
        raise ValueError("Неверный размер частично скачанного файла")
    completed = set(data["done"])
    count = (total + chunk_bytes - 1) // chunk_bytes
    lock = threading.Lock()
    started = time.monotonic()

    def chunk(index):
        if STATE["pause_requested"]():
            return
        a, b = index * chunk_bytes, min(total, (index + 1) * chunk_bytes) - 1
        for attempt in range(4):
            if STATE["pause_requested"]():
                return
            try:
                blob = fetch(a, b)
                if len(blob) != b - a + 1:
                    raise ValueError("Блок загрузки обрезан")
                with path.open("r+b") as handle:
                    handle.seek(a)
                    handle.write(blob)
                    handle.flush()
                    os.fsync(handle.fileno())
                with lock:
                    completed.add(index)
                    data["done"] = sorted(completed)
                    STATE["atomic_json"](metadata, data)
                    if len(completed) % 16 == 0 or len(completed) == count:
                        print(
                            f"wheel: {len(completed)}/{count} blocks; "
                            f"{time.monotonic() - started:.0f}s",
                            flush=True,
                        )
                return
            except (OSError, ValueError) as exc:
                if attempt == 3:
                    raise
                print(f"Блок {index}: повтор после {type(exc).__name__}", flush=True)
                time.sleep(1)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(chunk, [i for i in range(count) if i not in completed]))
    if len(completed) != count and STATE["pause_requested"]():
        raise STATE["Paused"]()
    actual = STATE["file_hash"](path)
    if actual != digest:
        # Старый временный загрузчик мог записать карту раньше данных блока.
        # Восстанавливаем пустые участки один раз; проверку полного хэша не обходим.
        empty = []
        if not _repair_attempted:
            with path.open("rb") as handle:
                for index in range(count):
                    if not handle.read(chunk_bytes).strip(b"\0"):
                        empty.append(index)
        if empty:
            data["done"] = sorted(completed - set(empty))
            data["repaired_zero_blocks"] = empty
            STATE["atomic_json"](metadata, data)
            print(f"Восстанавливаю пустые блоки: {empty}", flush=True)
            return download(
                path, total, digest, fetch, chunk_bytes, workers, _repair_attempted=True
            )
        raise ValueError(f"SHA-256 PyTorch не совпал ({actual}): установка запрещена")
    STATE["atomic_json"](path.with_suffix(".verified.json"), {"sha256": digest, "size": total})
    print(f"VERIFIED {path}", flush=True)


if __name__ == "__main__":
    try:
        download(Path("build/p22-wheels") / NAME, TOTAL, SHA256)
    except (STATE["Paused"], KeyboardInterrupt):
        print("Загрузка приостановлена. Готовые блоки сохранены.", flush=True)
        raise SystemExit(STATE["PAUSE_EXIT"]) from None
