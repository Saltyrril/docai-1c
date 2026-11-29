"""P22: слияние адаптера 0.8B на CPU, GGUF Q8_0 и регистрация в Ollama."""

import argparse
import hashlib
import json
import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

NAME = "docai-qwen35-08b-ft"
ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_converter(path, expected_commit):
    """Принимаем git-клон либо проверенный снимок исходников, сохранённый в P21."""
    snapshot = path / "p21-git-blobs.json"
    if snapshot.exists():
        metadata = json.loads(snapshot.read_text(encoding="utf-8"))
        if metadata["commit"] != expected_commit:
            raise ValueError("Другая версия конвертера")
        for name, expected in metadata["files"].items():
            source = (path / name).resolve()
            if not source.is_relative_to(path.resolve()):
                raise ValueError("Путь снимка вне папки конвертера")
            data = source.read_bytes()
            blob = b"blob " + str(len(data)).encode() + b"\0" + data
            if hashlib.sha1(blob).hexdigest() != expected:
                raise ValueError(f"Повреждён файл конвертера: {name}")
        return expected_commit
    if not (path / ".git").exists():
        raise ValueError("Нужен git-клон либо проверенный снимок конвертера P21")
    revision = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True)
    dirty = subprocess.check_output(
        ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"], text=True
    )
    if revision.strip() != expected_commit or dirty.strip():
        raise ValueError("Нужен неизменённый конвертер P21")
    return revision.strip()


def register(output):
    modelfile = output / "Modelfile"
    filename, projector = f"{NAME}.Q8_0.gguf", f"{NAME}.mmproj.gguf"
    modelfile.write_text(
        f'FROM "{(output / filename).resolve().as_posix()}"\n'
        f'FROM "{(output / projector).resolve().as_posix()}"\n'
        "TEMPLATE {{ .Prompt }}\nRENDERER qwen3.5\nPARSER qwen3.5\n"
        "PARAMETER num_ctx 8192\nPARAMETER temperature 0\nPARAMETER presence_penalty 0\n"
        'LICENSE """Apache-2.0: Qwen3.5-0.8B"""\n',
        encoding="utf-8",
    )
    subprocess.run(["ollama", "create", NAME, "-f", str(modelfile)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("data/finetune/p22_08b"))
    parser.add_argument("--out", type=Path, default=Path("data/models") / NAME)
    parser.add_argument("--llama", type=Path, default=Path("data/finetune/p21-llama-source"))
    args = parser.parse_args()
    result = json.loads((args.run / "training.json").read_text(encoding="utf-8"))
    if result["pilot"] or result["steps"] != result["target_steps"]:
        raise ValueError("Нужен завершённый основной прогон обучения")
    manifest = json.loads((args.run / "selection.json").read_text(encoding="utf-8"))
    cfg = manifest["config"]
    if cfg["lora"]["finetune_vision_layers"]:
        raise ValueError("Базовый проектор нельзя использовать после обучения vision-слоёв")
    helper = runpy.run_path(str(ROOT / "scripts/finetune_export_local.py"))
    revision = verify_converter(args.llama, helper["LLAMA_CPP_PIN"])
    if args.out.exists():
        previous = json.loads((args.out / "export_info.json").read_text(encoding="utf-8"))
        adapter_hash = sha256(args.run / "adapter/adapter_model.safetensors")
        if previous["adapter_sha256"] != adapter_hash or previous["selection"] != manifest:
            raise ValueError("Существующий экспорт получен из другого адаптера или выборки")
        for name, digest in previous["sha256"].items():
            if sha256(args.out / name) != digest:
                raise ValueError("Существующий экспорт повреждён")
        register(args.out)
        return
    os.environ.setdefault("HF_HOME", str(Path("data/models/hf_p22").resolve()))
    from huggingface_hub import snapshot_download

    base = Path(snapshot_download(cfg["base"], revision=cfg["revision"], local_files_only=True))
    models = Path(os.environ.get("OLLAMA_MODELS", Path.home() / ".ollama/models"))
    ref_manifest = json.loads(
        (models / "manifests/registry.ollama.ai/library/qwen3.5/0.8b").read_text(encoding="utf-8")
    )
    layers = {entry["mediaType"]: entry["digest"] for entry in ref_manifest["layers"]}
    references = [
        models / "blobs" / layers[f"application/vnd.ollama.image.{key}"].replace(":", "-")
        for key in ("model", "projector")
    ]
    # При экспорте GPU свободен; CPU-слияние уже проверено на P21.
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="p22-export-", dir=args.out.parent) as work:
        merged, staging = Path(work) / "merged", Path(work) / "output"
        staging.mkdir()
        model = AutoModelForImageTextToText.from_pretrained(
            base, dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
        )
        model = PeftModel.from_pretrained(model, args.run / "adapter", local_files_only=True)
        lora_b = [p for name, p in model.named_parameters() if "lora_B" in name]
        if not lora_b or any(not torch.isfinite(p).all() or not p.count_nonzero() for p in lora_b):
            raise ValueError("Адаптер содержит пустые или нечисловые матрицы")
        lora_b_count = len(lora_b)
        del lora_b
        model = model.merge_and_unload()
        model.save_pretrained(merged)
        del model
        for path in base.iterdir():
            if (
                path.is_file()
                and path.suffix in {".json", ".jinja", ".txt"}
                and path.name not in {"config.json", "model.safetensors.index.json"}
            ):
                shutil.copy2(path, merged / path.name)
        filename = f"{NAME}.Q8_0.gguf"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/finetune_export_local.py"),
                "_convert",
                str(args.llama.resolve()),
                str(merged.resolve()),
                "--no-mtp",
                "--outtype",
                "q8_0",
                "--outfile",
                str((staging / filename).resolve()),
            ],
            check=True,
        )
        sys.path.insert(0, str(args.llama / "gguf-py"))
        from gguf import GGUFReader

        helper["verify_layout"](GGUFReader(staging / filename), GGUFReader(references[0]))
        projector = f"{NAME}.mmproj.gguf"
        shutil.copyfile(references[1], staging / projector)
        info = {
            "name": NAME,
            "base_model": cfg["base"],
            "revision": cfg["revision"],
            "llama_cpp_commit": revision,
            "training": result,
            "selection": manifest,
            "lora_b_count": lora_b_count,
            "adapter_sha256": sha256(args.run / "adapter/adapter_model.safetensors"),
            "sha256": {n: sha256(staging / n) for n in (filename, projector)},
            "projector_source": "qwen3.5:0.8b; vision-слои заморожены",
        }
        (staging / "export_info.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        staging.rename(args.out)
    register(args.out)
    print(f"Модель установлена: {NAME}", flush=True)


if __name__ == "__main__":
    main()
