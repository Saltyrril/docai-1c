# Подготовка локальной витрины; данные и веса не входят в репозиторий.
$ErrorActionPreference = 'Stop'
uv run playwright install chromium
if ($LASTEXITCODE -ne 0) { throw 'Не удалось установить Chromium' }
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    throw 'Установите и запустите Ollama: https://ollama.com/download/windows'
}
ollama pull qwen3.5:2b-q4_K_M
if ($LASTEXITCODE -ne 0) { throw 'Не удалось загрузить модель Ollama' }
