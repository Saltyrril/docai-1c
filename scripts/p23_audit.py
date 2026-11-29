"""Аудит установленного Windows-окружения и путей во всей доступной истории Git."""

import hashlib
import importlib.metadata as metadata
import json
import re
import subprocess
from pathlib import Path

OUT = Path("reports/2026-11-30_p23_portfolio")
# Пустые/старые поля METADATA сверены с LICENSE поставляемого пакета.
VERIFIED = {
    "jinja2": "BSD-3-Clause",
    "chromadb": "Apache-2.0",
    "colorama": "BSD-3-Clause",
    "groovy": "Apache-2.0",
    "markdown-it-py": "MIT",
    "mdurl": "MIT",
    "pdfplumber": "MIT",
    "safehttpx": "Apache-2.0",
    "safetensors": "Apache-2.0",
    "tokenizers": "Apache-2.0",
    "scipy": "BSD-3-Clause (bundled notices apply)",
    "mmh3": "MIT",
    "sympy": "BSD-3-Clause",
    "mpmath": "BSD-3-Clause",
    "nodeenv": "BSD-3-Clause",
    "semantic-version": "BSD-3-Clause",
    "pymorphy3-dicts-ru": "MIT (code); CC-BY-SA-3.0 (dictionary data)",
    "pypdfium2": "Apache-2.0 OR BSD-3-Clause (helpers); bundled PDFium notices apply",
    "opencv-python-headless": "MIT (wrapper); Apache-2.0 (OpenCV); bundled notices apply",
}


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for dist in sorted(metadata.distributions(), key=lambda d: d.metadata["Name"].lower()):
        name = dist.metadata["Name"]
        if name == "docai-1c":
            continue
        key = re.sub(r"[-_.]+", "-", name.lower())
        expression = dist.metadata.get("License-Expression")
        license_ = VERIFIED.get(key) or expression or dist.metadata.get("License")
        if not license_:
            license_ = "; ".join(
                c for c in dist.metadata.get_all("Classifier", []) if c.startswith("License ::")
            )
        notices = []
        for file in dist.files or []:
            # Не читаем модельные кэши или данные пользователя: только текст лицензий пакета.
            if re.search(r"(license|copying|notice)", str(file), re.I):
                path = dist.locate_file(file)
                if path.is_file() and path.stat().st_size < 2_000_000:
                    notices.append(
                        {
                            "path": str(file).replace("\\", "/"),
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        }
                    )
        records.append(
            {
                "name": name,
                "version": dist.version,
                "license": license_,
                "source": f"https://pypi.org/project/{name}/{dist.version}/",
                "license_files": notices,
            }
        )
    payload = {
        "date": "2026-11-30",
        "scope": "installed Windows Python 3.12 environment",
        "lock_sha256": hashlib.sha256(Path("uv.lock").read_bytes()).hexdigest(),
        "packages": records,
    }
    (OUT / "licenses.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    table = [
        "# Лицензии установленного окружения",
        "",
        "Снимок Windows / Python 3.12 от 30.11.2026. Источники — METADATA и LICENSE",
        "установленных пакетов; SHA-256 файлов лицензий сохранены в licenses.json.",
        "Не является перечнем всех альтернативных пакетов для Linux из uv.lock.",
        "",
        "| Пакет | Версия | Лицензия |",
        "|---|---|---|",
    ]
    table += [
        f"| [{r['name']}]({r['source']}) | {r['version']} | {r['license']} |" for r in records
    ]
    (OUT / "licenses.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    names = sorted(
        set(
            git(
                "-c",
                "core.quotePath=false",
                "log",
                "--all",
                "--format=",
                "--name-only",
                "--no-renames",
            ).splitlines()
        )
        - {""}
    )
    forbidden = [p for p in names if re.search(r"(^|/)(data|real|private|uploads)(/|$)", p, re.I)]
    binaries = [p for p in names if re.search(r"\.(pdf|png|jpe?g|docx|xlsx|zip|7z|gguf)$", p, re.I)]
    audit = {
        "date": "2026-11-30",
        "head": git("rev-parse", "HEAD").strip(),
        "commits": int(git("rev-list", "--all", "--count")),
        "historical_paths": len(names),
        "data_or_private_paths": forbidden,
        "document_or_image_paths": binaries,
        "scope": "all locally reachable refs; no history changes",
    }
    (OUT / "history.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"packages={len(records)}, commits={audit['commits']}, data_paths={len(forbidden)}")


if __name__ == "__main__":
    main()
