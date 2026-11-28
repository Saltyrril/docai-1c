"""Локальное слияние готового адаптера P21 и экспорт GGUF для Ollama."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
NAME = "docai-qwen35-2b-ft"
BASE = "unsloth/Qwen3.5-2B"
BASE_FILE = "model.safetensors-00001-of-00001.safetensors"
BASE_SHA256 = "aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1"
LLAMA_CPP_PIN = "5f837145d86ecc62333f3b83835c64275fdaa90e"
PEFT_VERSION = "0.21.2"
MODEL_FILE = f"{NAME}.Q8_0.gguf"
PROJECTOR_FILE = f"{NAME}.mmproj-f16.gguf"
ADAPTER_SIZE = 67_332_688
LORA_B_COUNT = 186
LORA_PARAMETER_COUNT = 16_819_200
PROJECTOR_PATCH_WEIGHTS = {"v.patch_embd.weight", "v.patch_embd.weight.1"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def training_info(log_path, previous_path):
    logs = read_json(log_path)
    previous = read_json(previous_path)
    losses = [entry["loss"] for entry in logs if "loss" in entry]
    eval_losses = [[entry["step"], entry["eval_loss"]] for entry in logs if "eval_loss" in entry]
    steps = max((entry.get("step", 0) for entry in logs), default=0)
    if steps != 150 or not losses or not eval_losses or eval_losses[-1][0] != steps:
        raise ValueError("Нужна полная история обучения P21 до оценки на шаге 150.")
    return {
        "steps": steps,
        "train_loss_first_last": [losses[0], losses[-1]],
        "eval_loss": eval_losses,
        "train_config": previous["train_config"],
        "dataset": previous.get("dataset"),
        "train_examples_used": previous.get("train_examples_used"),
        "quick_check": previous["quick_check"],
        "training_versions": previous["versions"],
    }


def reference_blobs(models):
    manifest = models / "manifests/registry.ollama.ai/library/qwen3.5/2b-q8_0"
    layers = {entry["mediaType"]: entry["digest"] for entry in read_json(manifest)["layers"]}
    return tuple(
        models / "blobs" / layers[f"application/vnd.ollama.image.{kind}"].replace(":", "-")
        for kind in ("model", "projector")
    )


def merge_adapter(base, adapter, destination):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(
        base, dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
    )
    model = PeftModel.from_pretrained(model, adapter, local_files_only=True)
    parameters = [(name, param) for name, param in model.named_parameters() if "lora_" in name]
    matrices = [(name, param) for name, param in parameters if "lora_B" in name]
    zero = [name for name, param in matrices if not param.count_nonzero().item()]
    nonfinite = [name for name, param in parameters if not torch.isfinite(param).all().item()]
    count = sum(param.numel() for _, param in parameters)
    print(f"Матриц lora_B: {len(matrices)}, нулевых: {len(zero)}, параметров LoRA: {count}")
    if len(matrices) != LORA_B_COUNT or count != LORA_PARAMETER_COUNT or zero or nonfinite:
        raise ValueError(f"Адаптер P21 не прошёл проверку: нулевые {zero}, NaN/Inf {nonfinite}")
    del matrices, parameters
    model = model.merge_and_unload()
    model.save_pretrained(destination)
    for path in base.iterdir():
        if (
            path.is_file()
            and path.suffix in {".json", ".jinja", ".txt"}
            and path.name not in {"config.json", "model.safetensors.index.json"}
        ):
            shutil.copyfile(path, destination / path.name)


def convert(llama, merged, output):
    for name, options in (
        (MODEL_FILE, ["--no-mtp", "--outtype", "q8_0"]),
        (PROJECTOR_FILE, ["--mmproj", "--outtype", "f16"]),
    ):
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "_convert",
                str(llama),
                str(merged),
                *options,
                "--outfile",
                str(output / name),
            ],
            check=True,
        )
    projector = output / PROJECTOR_FILE
    if not projector.exists():
        (prefixed,) = output.glob("*mmproj*.gguf")
        prefixed.rename(projector)


def gguf_info(reader):
    return {
        label: reader.fields[key].contents() if key in reader.fields else None
        for label, key in (
            ("architecture", "general.architecture"),
            ("file_type", "general.file_type"),
            ("projector_type", "clip.projector_type"),
        )
    } | {"tensors": len(reader.tensors)}


def tensor_layout(reader):
    return {
        tensor.name: (tuple(int(size) for size in tensor.shape), tensor.tensor_type.name)
        for tensor in reader.tensors
    }


def verify_layout(actual, reference, projector=False):
    expected = tensor_layout(reference)
    if projector:
        # Режим F16 меняет BF16 и два F32-тензора свёртки на входе энкодера.
        expected = {
            name: (shape, "F16" if dtype == "BF16" or name in PROJECTOR_PATCH_WEIGHTS else dtype)
            for name, (shape, dtype) in expected.items()
        }
    actual_layout = tensor_layout(actual)
    if actual_layout != expected:
        different = sorted(
            name
            for name in actual_layout.keys() | expected.keys()
            if actual_layout.get(name) != expected.get(name)
        )
        raise ValueError(f"Раскладка GGUF отличается от официальной: {', '.join(different[:10])}")
    prefix = "clip." if projector else "qwen35."
    actual_metadata = {
        key: field.contents() for key, field in actual.fields.items() if key.startswith(prefix)
    }
    expected_metadata = {
        key: field.contents() for key, field in reference.fields.items() if key.startswith(prefix)
    }
    if actual_metadata != expected_metadata:
        different = sorted(
            key
            for key in actual_metadata.keys() | expected_metadata.keys()
            if actual_metadata.get(key) != expected_metadata.get(key)
        )
        raise ValueError(f"Метаданные GGUF отличаются от официальных: {', '.join(different)}")


def verify_gguf(llama, output, references):
    sys.path.insert(0, str(llama / "gguf-py"))
    from gguf import GGUFReader

    headers = {}
    for name, reference, projector in zip(
        (MODEL_FILE, PROJECTOR_FILE), references, (False, True), strict=True
    ):
        reader = GGUFReader(output / name)
        info = gguf_info(reader)
        if projector:
            expected = {
                "architecture": "clip",
                "projector_type": "qwen3vl_merger",
                "file_type": 1,
                "tensors": 298,
            }
        else:
            expected = {"architecture": "qwen35", "file_type": 7, "tensors": 320}
        if any(info[key] != value for key, value in expected.items()):
            raise ValueError(f"Неверный заголовок {name}: {info}")
        verify_layout(reader, GGUFReader(reference), projector)
        headers[name] = info
        print(f"{name}: {info['architecture']}, {info['tensors']} тензоров, раскладка сверена")
    return headers


def write_export_info(staging, gguf, metadata, versions, base_hash, adapter_weights, revision):
    info = {
        **metadata,
        "name": NAME,
        "base_model": BASE,
        "base_sha256": base_hash,
        "adapter_sha256": sha256(adapter_weights),
        "exported_by": "finetune_export_local.py: PEFT bf16 CPU + llama.cpp",
        "versions": versions,
        "llama_cpp_commit": revision,
        "gguf": gguf,
        "sha256": {name: sha256(staging / name) for name in gguf},
        "sizes": {name: (staging / name).stat().st_size for name in gguf},
    }
    (staging / "export_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    shutil.copyfile(ROOT / "notebooks" / f"Modelfile.{NAME}", staging / "Modelfile")


def export(args):
    base, adapter, llama, output = (
        path.resolve() for path in (args.base_dir, args.adapter_dir, args.llama_cpp, args.out)
    )
    if output.exists():
        raise ValueError(f"Папка экспорта уже существует: {output}. Укажите свободный путь.")
    adapter_weights = adapter / "adapter_model.safetensors"
    if adapter_weights.stat().st_size != ADAPTER_SIZE:
        raise ValueError(f"Неверный размер адаптера P21: {adapter_weights}")
    adapter_config = read_json(adapter / "adapter_config.json")
    if (
        adapter_config["base_model_name_or_path"] != BASE
        or adapter_config["r"] != 16
        or adapter_config["lora_alpha"] != 16
    ):
        raise ValueError("Конфигурация адаптера не соответствует обучению P21.")
    metadata = training_info(args.log_history, args.previous_export)
    revision = subprocess.check_output(
        ["git", "-C", str(llama), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != LLAMA_CPP_PIN:
        raise ValueError(f"Нужен llama.cpp на коммите {LLAMA_CPP_PIN}, найден {revision}.")
    if subprocess.check_output(
        ["git", "-C", str(llama), "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip():
        raise ValueError("У llama.cpp есть локальные изменения отслеживаемых файлов.")
    references = reference_blobs(args.ollama_models)
    for reference in references:
        if not reference.is_file():
            raise FileNotFoundError(reference)
    base_hash = sha256(base / BASE_FILE)
    if base_hash != BASE_SHA256:
        raise ValueError(f"SHA-256 базовых весов {BASE} не совпал: {base_hash}")
    versions = {
        package: importlib.metadata.version(package)
        for package in ("transformers", "peft", "torch", "accelerate", "huggingface_hub")
    }
    if versions["peft"] != PEFT_VERSION:
        raise ValueError(f"Для экспорта нужен PEFT {PEFT_VERSION}, найден {versions['peft']}.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="p21-export-", dir=output.parent) as work:
        merged = Path(work) / "merged"
        staging = Path(work) / "output"
        staging.mkdir()
        merge_adapter(base, adapter, merged)
        convert(llama, merged, staging)
        gguf = verify_gguf(llama, staging, references)
        write_export_info(staging, gguf, metadata, versions, base_hash, adapter_weights, revision)
        staging.rename(output)
    print(f"Экспорт готов: {output}")


def main():
    if sys.argv[1:2] == ["_convert"]:
        llama = Path(sys.argv[2])
        sys.path[:0] = [str(llama), str(llama / "gguf-py")]
        from conversion import qwen

        qwen.Qwen3_5TextModel._SHARED_INPUT_MERGES = ()
        converter = str(llama / "convert_hf_to_gguf.py")
        sys.argv = [converter, *sys.argv[3:]]
        runpy.run_path(converter, run_name="__main__")
        return

    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base-dir", "adapter-dir", "llama-cpp", "log-history", "previous-export"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "data/models" / NAME)
    models = os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama/models"
    parser.add_argument("--ollama-models", type=Path, default=models)
    try:
        export(parser.parse_args())
    except importlib.metadata.PackageNotFoundError as exc:
        parser.exit(1, f"Не установлена зависимость {exc.name}. См. docs/FINETUNE.md.\n")
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Экспорт остановлен: {exc}\n")


if __name__ == "__main__":
    main()
