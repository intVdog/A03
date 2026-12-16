# 激活本项目 Windows 运行环境（等价于 Linux 下的 source scripts/env.sh）
#
#   . .\scripts\env.ps1
#
# 说明：环境位于 env\venv（基于本机 Anaconda 的 Python 3.9 + torch 2.7.1+cu118），
# 由 scripts\setup_env.ps1 创建；这里只设置 PATH / PYTHONPATH 等，不改动全局。

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Venv = Join-Path $ProjectRoot "env\venv"
$VenvScripts = Join-Path $Venv "Scripts"

if (-not (Test-Path (Join-Path $VenvScripts "python.exe"))) {
    throw "未找到环境：$Venv。请先运行 pwsh -File scripts\setup_env.ps1"
}

$env:PROJECT_ROOT = $ProjectRoot
$env:VIRTUAL_ENV = $Venv

$pathParts = $env:PATH -split ';'
if ($pathParts -notcontains $VenvScripts) {
    $env:PATH = "$VenvScripts;$env:PATH"
}

$env:PYTHONPATH = "$ProjectRoot\src;$ProjectRoot"
if (-not $env:HF_ENDPOINT) { $env:HF_ENDPOINT = "https://hf-mirror.com" }
if (-not $env:OMP_NUM_THREADS) { $env:OMP_NUM_THREADS = "8" }
if (-not $env:OPENBLAS_NUM_THREADS) { $env:OPENBLAS_NUM_THREADS = "8" }
if (-not $env:MPLCONFIGDIR) {
    $env:MPLCONFIGDIR = Join-Path $ProjectRoot "env\mpl"
    New-Item -ItemType Directory -Force -Path $env:MPLCONFIGDIR | Out-Null
}

$env:PYTHONIOENCODING = "utf-8"

python -c "import sys, torch, cv2, ultralytics; print(f'[env] python={sys.version.split()[0]} torch={torch.__version__} cuda={torch.cuda.is_available()} cv2={cv2.__version__} ultralytics={ultralytics.__version__}')"
