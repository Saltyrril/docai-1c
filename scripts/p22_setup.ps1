# Отдельное нативное окружение обучения; приложение продолжает работать в .venv.
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$python = Join-Path (Get-Location) 'build\p22-train\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    uv venv build/p22-train --python 3.12
    if ($LASTEXITCODE -ne 0) { throw 'Не удалось создать окружение P22' }
}
uv pip install --python $python 'torch==2.8.0' 'torchvision==0.23.0' --index-url https://download.pytorch.org/whl/cu126
if ($LASTEXITCODE -ne 0) { throw 'Не удалось установить PyTorch CUDA 12.6' }
uv pip install --python $python -r configs/finetune/p22_requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Не удалось установить Unsloth' }
uv pip freeze --python $python | Set-Content -LiteralPath build/p22-train-freeze.txt -Encoding utf8
Write-Host 'Окружение установлено. Проверка CUDA и пробное обучение выполняются отдельно, когда GPU свободен.'
