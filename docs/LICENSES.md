# Лицензии кода, моделей и инструментов

Проверено 30.11.2026. Собственный код проекта — [MIT](../LICENSE), автор Saltyrril.
MIT проекта не меняет лицензии сторонних весов, словарей, схем и программ.
Новых Python-зависимостей в P23 нет: Gradio уже использовалась в разметке P8.

## Модели

| Модель / артефакт | Лицензия | Проверенный первоисточник |
|---|---|---|
| Qwen3.5-2B, Q4_K_M и Q8_0 в Ollama, vision/mmproj | Apache-2.0 | [LICENSE Qwen](https://huggingface.co/Qwen/Qwen3.5-2B/blob/main/LICENSE) |
| Qwen3.5-0.8B, Q8_0 в опытах P22 | Apache-2.0 | [Карточка и LICENSE](https://huggingface.co/Qwen/Qwen3.5-0.8B) |
| Исходные веса Unsloth Qwen3.5-2B / 0.8B | Apache-2.0 | [2B](https://huggingface.co/unsloth/Qwen3.5-2B), [0.8B](https://huggingface.co/unsloth/Qwen3.5-0.8B) |
| Qwen3-Embedding-0.6B | Apache-2.0 | [Карточка](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) |
| Qwen3-Reranker-0.6B (сравнение P19) | Apache-2.0 | [Карточка](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) |
| BAAI/bge-reranker-v2-m3 (умолчание RAG) | Apache-2.0 | [Метаданные издателя](https://huggingface.co/BAAI/bge-reranker-v2-m3/blob/main/README.md) |
| Адаптеры и объединённые модели docai-qwen35-2b-ft / docai-qwen35-08b-ft | Производные от базы Apache-2.0 | При распространении сохранять лицензию базы и уведомления; веса в Git не включены |

Квантизация и mmproj не отменяют лицензию исходных весов. При публикации
производных весов нужно сохранить Apache-2.0, NOTICE при наличии и указать изменения.
В текущем репозитории публикуются код подготовки и отчёты, а не веса.

## Прямые библиотеки приложения

Каждая зависимость из `pyproject.toml` сверена с METADATA и файлами LICENSE
установленной версии. Ссылки на версии и SHA-256 поставляемых лицензий —
в [машинном снимке](../reports/2026-11-30_p23_portfolio/licenses.json).

| Библиотека | Версия проверенного окружения | Лицензия |
|---|---|---|
| pydantic | 2.14.3 | MIT |
| typer | 0.29.1 | MIT; встроенный код Click — BSD-3-Clause |
| rich | 15.0.0 | MIT |
| Faker | 40.54.0 | MIT |
| Jinja2 | 3.1.6 | BSD-3-Clause |
| playwright | 1.65.2 | Apache-2.0; Node и встроенные компоненты сохраняют свои notices |
| pypdfium2 | 5.15.2 | Apache-2.0 либо BSD-3-Clause для helpers; PDFium и зависимости — отдельные notices |
| opencv-python-headless | 5.0.0.93 | MIT для упаковки, Apache-2.0 для OpenCV; см. LICENSE-3RD-PARTY.txt |
| PyYAML | 6.0.3 | MIT |
| lxml | 6.1.3 | BSD-3-Clause; libxml2/libxslt и встроенный код — LICENSES.txt |
| gradio | 6.32.0 | Apache-2.0; встроенные библиотеки — собственные notices |
| pillow | 13.0.0 | MIT-CMU (PIL); кодеки сохраняют свои лицензии |
| pdfplumber | 0.11.10 | MIT |
| fastapi | 0.163.0 | MIT |
| uvicorn | 0.54.0 | BSD-3-Clause |
| python-multipart | 0.0.33 | Apache-2.0 |
| sentence-transformers | 6.3.0 | Apache-2.0 |
| chromadb | 1.5.9 | Apache-2.0 |
| pymorphy3 | 2.0.6 | MIT; словарные данные имеют отдельную лицензию ниже |

Инструменты разработки: pytest 9.2.0, ruff 0.17.5, pre-commit 4.7.0,
pytest-cov 7.1.0 — MIT; backend uv_build — MIT/Apache-2.0.

## Транзитивные зависимости и данные

[Инвентаризация 144 установленных пакетов](../reports/2026-11-30_p23_portfolio/licenses.md)
включает версии и лицензии каждого пакета Windows-окружения; JSON содержит хэши
LICENSE/NOTICE, в том числе вложенных компонентов. Это снимок данного окружения,
а не утверждение о всех сборках всех ОС из lock-файла. Переустановка на другой
платформе или обновление зависимостей требуют повторного аудита.

- **pymorphy3-dicts-ru**: MIT относится к Python-коду, **CC-BY-SA-3.0** — к данным
  словаря OpenCorpora. Это явно написано в METADATA установленного пакета;
  [репозиторий словарей](https://github.com/no-plagiarism/pymorphy3-dicts),
  [OpenCorpora](https://opencorpora.org/), [CC-BY-SA-3.0](https://creativecommons.org/licenses/by-sa/3.0/).
  При распространении словаря и его изменений нужны атрибуция и соответствующие условия ShareAlike.
- **certifi** — MPL-2.0; **orjson** — MPL-2.0 AND (Apache-2.0 OR MIT);
  **tqdm** — MPL-2.0 AND MIT по установленным METADATA. Нельзя обозначать всё
  окружение как «только MIT/Apache/BSD». Условия MPL относятся к охваченным файлам;
  [текст MPL и FAQ](https://www.mozilla.org/en-US/MPL/2.0/FAQ/).
- PyTorch, NumPy, SciPy, PDFium, Playwright и OpenCV содержат сторонние компоненты
  с дополнительными BSD/MIT/Apache/Unicode/FreeType и другими notices.
  Не удалять их из бинарных дистрибутивов; конкретные списки поставляются внутри wheel.
- У tokenizers 0.23.3 нет файла LICENSE в установленном wheel: Apache-2.0
  дополнительно сверена с [LICENSE исходного проекта](https://github.com/huggingface/tokenizers/blob/main/LICENSE).

## Отдельное окружение обучения P21/P22

Оно не устанавливается командами README и не является зависимостью демо.

| Инструмент | Лицензия | Источник |
|---|---|---|
| Unsloth | Apache-2.0 | [LICENSE](https://github.com/unslothai/unsloth/blob/main/LICENSE) |
| unsloth_zoo | LGPL-3.0-or-later | [LICENSE](https://github.com/unslothai/unsloth-zoo/blob/main/LICENSE), исключение D80 |
| transformers, tokenizers, datasets, accelerate, PEFT, TRL | Apache-2.0 | [Организация и исходники](https://github.com/huggingface) |
| torch, torchvision | BSD-3-Clause для основного кода + лицензии включённых компонентов | [torch](https://github.com/pytorch/pytorch/blob/main/LICENSE), [torchvision](https://github.com/pytorch/vision/blob/main/LICENSE) |
| Triton / triton-windows | MIT | [Triton](https://github.com/triton-lang/triton/blob/main/LICENSE), [Windows](https://github.com/woct0rdho/triton-windows) |
| bitsandbytes | MIT | [LICENSE](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/main/LICENSE) |
| xformers | BSD-3-Clause | [LICENSE](https://github.com/facebookresearch/xformers/blob/main/LICENSE) |
| llama.cpp / конвертер GGUF | MIT | [LICENSE](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE) |

LGPL-исключение уже принято для отдельного обучения в D80; MIT проекта его не отменяет.
CUDA и драйвер NVIDIA — внешние компоненты с условиями NVIDIA; здесь не распространяются.

## Внешние программы и нормативные схемы

- [Ollama — MIT](https://github.com/ollama/ollama/blob/main/LICENSE).
- [Tesseract — Apache-2.0](https://github.com/tesseract-ocr/tesseract/blob/main/LICENSE),
  [русские traineddata — Apache-2.0](https://github.com/tesseract-ocr/tessdata/blob/main/LICENSE).
- Chromium имеет BSD-лицензию и множество сторонних лицензий; устанавливается
  Playwright отдельно. [Лицензии Chromium](https://www.chromium.org/chromium-projects/).
- Python — PSF-2.0; uv — MIT/Apache-2.0. 1С — проприетарная внешняя платформа,
  в репозиторий не включена; доступность учебной версии не означает MIT.
- XSD ФНС в `src/docai/edo/xsd/` — внешняя нормативная схема, сохранена без правок
  (D30); собственная MIT не является заявлением авторства или перелицензирования XSD.

Репозиторий распространяет исходники проекта и инструкции установки зависимостей.
При подготовке установщика с библиотеками, весами, словарём или браузером
нужно включить соответствующие тексты лицензий и notices, а для copyleft-компонентов
выполнить применимые требования к исходникам. Эта проверка не заменяет такие notices.
