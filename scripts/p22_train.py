"""P22: bf16 LoRA 0.8B в отдельном окружении; test не читается."""

import argparse
import copy
import hashlib
import importlib
import importlib.metadata
import json
import os
import random
import runpy
import time
import uuid
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

STATE = runpy.run_path(str(Path(__file__).with_name("p22_state.py")))


def wait_for_power(power):
    while power["on_ac_power"]() is False:
        if STATE["pause_requested"]():
            raise SystemExit(STATE["PAUSE_EXIT"])
        time.sleep(1)
    if STATE["pause_requested"]():
        raise SystemExit(STATE["PAUSE_EXIT"])


def read_rows(path, split):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if not rows or any(row["meta"]["split"] != split for row in rows):
        raise ValueError(f"Неверная часть датасета: ожидалась {split}")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Повторяющиеся id примеров")
    return rows


def balanced_subset(rows, count, seed):
    """Равные квоты text/clean/scan/photo, без замены короткими из другой группы."""
    kinds = ("text", "clean", "scan", "photo")
    if count % len(kinds):
        raise ValueError("Число примеров должно быть кратно четырём")
    rng = random.Random(seed)
    selected = []
    for kind in kinds:
        group = sorted((r for r in rows if r["meta"]["kind"] == kind), key=lambda r: r["id"])
        selected.extend(rng.sample(group, count // len(kinds)))
    rng.shuffle(selected)
    return selected


def hydrate(row, root):
    from PIL import Image

    value = copy.deepcopy(row)
    for message in value["messages"]:
        for content in message["content"]:
            if content["type"] == "image":
                path = (root / content["image"]).resolve()
                if not path.is_relative_to(root.resolve()):
                    raise ValueError("Картинка вне SFT-датасета")
                with Image.open(path) as image:
                    content["image"] = image.convert("RGB")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/finetune/p22_local_08b.yaml"))
    parser.add_argument("--pilot", action="store_true", help="Четыре шага, по одному на вид входа")
    args = parser.parse_args()
    import yaml

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root, out = Path(cfg["dataset"]), Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    previous = out / "training.json"
    adapter_marker = out / "adapter/p22_adapter_complete.json"
    if not args.pilot and previous.exists() and adapter_marker.exists():
        completed = json.loads(previous.read_text(encoding="utf-8"))
        selection = json.loads((out / "selection.json").read_text(encoding="utf-8"))
        marker = json.loads(adapter_marker.read_text(encoding="utf-8"))
        if (
            completed["steps"] == cfg["train"]["max_steps"]
            and selection["config"] == cfg
            and STATE["file_hash"](out / "adapter/adapter_model.safetensors") == marker["sha256"]
        ):
            print("Обучение завершено ранее; сохранённый адаптер не переобучается.", flush=True)
            return
    power = runpy.run_path(str(Path(__file__).resolve().parents[1] / "src/docai/eval/power.py"))
    wait_for_power(power)
    # Кэш и компиляция изолированы от основного окружения.
    os.environ.setdefault("HF_HOME", str(Path("data/models/hf_p22").resolve()))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    # Патчи должны применяться до импорта torch/transformers/trl.
    FastVisionModel = importlib.import_module("unsloth").FastVisionModel
    UnslothVisionDataCollator = importlib.import_module("unsloth.trainer").UnslothVisionDataCollator

    import torch
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Для этого эксперимента нужны CUDA и bf16 на GPU")
    train_rows = read_rows(root / "train.jsonl", "train")
    val_rows = read_rows(root / "val.jsonl", "val")
    if {r["meta"]["doc_id"] for r in train_rows} & {r["meta"]["doc_id"] for r in val_rows}:
        raise ValueError("Пересечение документов train и val")
    model, processor = FastVisionModel.from_pretrained(
        cfg["base"],
        revision=cfg["revision"],
        load_in_4bit=False,
        dtype=torch.bfloat16,
        use_gradient_checkpointing="unsloth",
        max_seq_length=cfg["max_seq_length"],
    )
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=cfg["lora"]["finetune_vision_layers"],
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["alpha"],
        lora_dropout=cfg["lora"]["dropout"],
        bias="none",
        random_state=cfg["seed"],
        use_rslora=False,
    )
    collator = UnslothVisionDataCollator(
        model,
        processor,
        resize="max",
        max_seq_length=cfg["max_seq_length"],
        train_on_responses_only=True,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )
    # Длинные примеры отбрасываются целиком: обрезка эталонного JSON недопустима.
    lengths_path = out / "lengths.json"
    source_hash = hashlib.sha256((root / "train.jsonl").read_bytes()).hexdigest()
    length_key = {"source_sha256": source_hash, "base": cfg["base"], "revision": cfg["revision"]}
    saved = json.loads(lengths_path.read_text(encoding="utf-8")) if lengths_path.exists() else {}
    lengths = saved.get("lengths", {}) if saved.get("key") == length_key else {}
    for i, row in enumerate(train_rows + val_rows):
        if row["id"] not in lengths:
            value = hydrate(row, root)
            images = [
                c["image"] for m in value["messages"] for c in m["content"] if c["type"] == "image"
            ]
            text = processor.apply_chat_template(value["messages"], tokenize=False)
            encoded = processor(text=[text], images=images or None)
            lengths[row["id"]] = len(encoded["input_ids"][0])
        if i % 50 == 0:
            print(f"Длины: {i + 1}/{len(train_rows) + len(val_rows)}", flush=True)
            STATE["atomic_json"](lengths_path, {"key": length_key, "lengths": lengths})
    STATE["atomic_json"](lengths_path, {"key": length_key, "lengths": lengths})
    eligible = [r for r in train_rows if lengths[r["id"]] <= cfg["max_seq_length"]]
    chosen = balanced_subset(eligible, cfg["train_examples"], cfg["seed"])
    validation = balanced_subset(
        [r for r in val_rows if lengths[r["id"]] <= cfg["max_seq_length"]],
        cfg["eval_examples"],
        cfg["seed"],
    )
    manifest = {
        "config": cfg,
        "source_sha256": source_hash,
        "train_ids": [r["id"] for r in chosen],
        "val_ids": [r["id"] for r in validation],
        "eligible": len(eligible),
        "dropped_long": len(train_rows) - len(eligible),
        "mix": dict(Counter(r["meta"]["kind"] for r in chosen)),
    }
    manifest_path = out / "selection.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Выборка изменилась: нельзя продолжать старый эксперимент")
    STATE["atomic_json"](manifest_path, manifest)
    if args.pilot:
        chosen = [
            next(r for r in chosen if r["meta"]["kind"] == kind)
            for kind in ("text", "clean", "scan", "photo")
        ]
    data = [{"messages": hydrate(r, root)["messages"]} for r in chosen]
    eval_data = [{"messages": hydrate(r, root)["messages"]} for r in validation]
    tokenizer = getattr(processor, "tokenizer", processor)
    for row, item in zip(chosen, data, strict=True):
        batch = collator([item])
        target = row["messages"][1]["content"][0]["text"]
        labels = batch["labels"][0]
        if len(batch["input_ids"][0]) > cfg["max_seq_length"]:
            raise ValueError("Коллатор превысил проверенную длину")
        if target not in tokenizer.decode(batch["input_ids"][0][labels != -100]):
            raise ValueError("Коллатор обрезал или замаскировал эталонный JSON")
    pilot = args.pilot
    train_cfg = cfg["train"]
    checkpoint_dir = out / ("pilot_checkpoints" if pilot else "checkpoints")

    class Budget(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            self.started = time.monotonic()
            self.previous = self.started
            self.step_seconds = []
            torch.cuda.reset_peak_memory_stats()

        def on_step_begin(self, args, state, control, **kwargs):
            wait_for_power(power)
            return control

        def on_save(self, args, state, control, **kwargs):
            STATE["seal_checkpoint"](Path(args.output_dir) / f"checkpoint-{state.global_step}")
            return control

        def on_step_end(self, args, state, control, **kwargs):
            now = time.monotonic()
            self.step_seconds.append(now - self.previous)
            self.previous = now
            if STATE["pause_requested"]() or now - self.started > train_cfg["time_budget_min"] * 60:
                control.should_save = control.should_training_stop = True
            return control

    FastVisionModel.for_training(model)
    budget = Budget()
    trainer = SFTTrainer(
        model=model,
        tokenizer=processor,
        data_collator=collator,
        train_dataset=data,
        eval_dataset=eval_data,
        callbacks=[budget],
        args=SFTConfig(
            output_dir=str(checkpoint_dir),
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=1 if pilot else train_cfg["grad_accum"],
            max_steps=4 if pilot else train_cfg["max_steps"],
            bf16=True,
            fp16=False,
            warmup_steps=0 if pilot else train_cfg["warmup_steps"],
            learning_rate=train_cfg["learning_rate"],
            lr_scheduler_type="cosine",
            optim="adamw_8bit",
            weight_decay=0.01,
            logging_steps=1,
            save_steps=train_cfg["save_steps"],
            save_total_limit=2,
            eval_strategy="no" if pilot else "steps",
            eval_steps=50,
            seed=cfg["seed"],
            data_seed=cfg["seed"],
            report_to="none",
            remove_unused_columns=False,
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
            max_length=cfg["max_seq_length"],
            dataloader_num_workers=0,
            dataloader_pin_memory=False,
        ),
    )
    last = STATE["last_complete_checkpoint"](checkpoint_dir)
    target = 4 if pilot else train_cfg["max_steps"]
    saved_state = (
        json.loads((Path(last) / "trainer_state.json").read_text(encoding="utf-8")) if last else {}
    )
    started = time.monotonic()
    recovered = saved_state.get("global_step") == target
    if recovered:
        # Если выключение произошло после последнего чекпоинта, повторно учиться не нужно.
        model.load_adapter(last, adapter_name="default", is_trainable=True)
    else:
        ready = (
            Path(os.environ["P22_TRAINING_READY"]) if os.environ.get("P22_TRAINING_READY") else None
        )
        if ready:
            ready.touch()
        try:
            trainer.train(resume_from_checkpoint=last)
        except KeyboardInterrupt:
            print("Обучение прервано; продолжение с последнего целого чекпоинта.", flush=True)
            raise SystemExit(STATE["PAUSE_EXIT"]) from None
        finally:
            if ready:
                ready.unlink(missing_ok=True)
    result = {
        "pilot": pilot,
        "steps": target if recovered else trainer.state.global_step,
        "target_steps": target,
        "recovered_completed_checkpoint": recovered,
        "seconds": None if recovered else time.monotonic() - started,
        "peak_allocated_mib": None if recovered else torch.cuda.max_memory_allocated() / 1024**2,
        "peak_reserved_mib": None if recovered else torch.cuda.max_memory_reserved() / 1024**2,
        "step_seconds": [] if recovered else budget.step_seconds,
        "versions": {
            package: importlib.metadata.version(package)
            for package in ("torch", "unsloth", "unsloth_zoo", "transformers", "trl", "peft")
        },
        "log_history": saved_state.get("log_history", [])
        if recovered
        else trainer.state.log_history,
    }
    STATE["atomic_json"](out / ("pilot.json" if pilot else "training.json"), result)
    if result["steps"] != result["target_steps"]:
        print("Пауза: сохранён полный чекпоинт; обучение ещё не завершено.", flush=True)
        raise SystemExit(STATE["PAUSE_EXIT"])
    if not pilot:
        if STATE["pause_requested"]():
            raise SystemExit(STATE["PAUSE_EXIT"])
        if not out.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
            raise ValueError("Папка адаптера должна быть внутри проекта")
        with TemporaryDirectory(prefix="adapter-work-", dir=out) as work:
            staging = Path(work) / "adapter"
            model.save_pretrained(str(staging))
            processor.save_pretrained(str(staging))
            STATE["atomic_json"](
                staging / "p22_adapter_complete.json",
                {"sha256": STATE["file_hash"](staging / "adapter_model.safetensors")},
            )
            destination = out / "adapter"
            if destination.exists():
                destination.rename(out / f"adapter-incomplete-{uuid.uuid4().hex}")
            staging.rename(destination)
    print(json.dumps({k: v for k, v in result.items() if k != "log_history"}), flush=True)


if __name__ == "__main__":
    main()
