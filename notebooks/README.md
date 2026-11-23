# notebooks/

Ноутбуки для Google Colab: дообучение Qwen3.5-2B (LoRA) и тяжёлые эксперименты,
которые не помещаются в 4 ГБ VRAM ноутбука.

Правило: в ноутбуки не попадают реальные документы из data/real/.

| Файл | Что это |
|---|---|
| `finetune_qwen35_2b.ipynb` | Дообучение Qwen3.5-2B (16-битная LoRA, Unsloth) на датасете `docai finetune build`, экспорт GGUF Q8_0 + mmproj. Инструкция — [docs/FINETUNE.md](../docs/FINETUNE.md), решения — D77 |
| `export_cpu_qwen35_2b.ipynb` | Экспорт готового адаптера в GGUF без GPU (Colab CPU): слияние `peft` на процессоре и та же конвертация, что в основном ноутбуке. Когда GPU недоступен из-за лимитов Colab — D78 |
| `Modelfile.docai-qwen35-2b-ft` | Modelfile Ollama для результата (такой же ноутбук кладёт рядом с GGUF); подключение — `scripts/finetune_install.ps1` |

Ноутбуки хранятся без вывода ячеек.
