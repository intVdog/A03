# 从零重建 Windows 运行环境（本机实测：Anaconda Python 3.9.7 + torch 2.7.1+cu118）
#
#   powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1
#   . .\scripts\env.ps1
#
# 思路与 Linux 版 setup_env.sh 一致：不重装 torch，直接复用基础解释器里已装好的
# torch/torchvision（venv 用 --system-site-packages），其余依赖装进 env\venv。
# 这样省掉 2GB+ 的 CUDA 轮子下载，同时保留 GPU 推理能力。

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $ProjectRoot

$Venv = Join-Path $ProjectRoot "env\venv"
$Index = if ($env:PIP_INDEX_URL) { $env:PIP_INDEX_URL } else { "https://pypi.tuna.tsinghua.edu.cn/simple" }

# 1) 选择带 torch 的基础解释器
$Candidates = @(
    "D:\anaconda3\python.exe",
    "C:\ProgramData\anaconda3\python.exe",
    (Join-Path $env:USERPROFILE "anaconda3\python.exe"),
    (Join-Path $env:USERPROFILE "miniconda3\python.exe")
)
$Base = $null
foreach ($c in $Candidates) { if (Test-Path $c) { $Base = $c; break } }
if (-not $Base) {
    $Base = (Get-Command python -ErrorAction SilentlyContinue).Source
}
if (-not $Base) { throw "未找到 Python，请先安装 Python 3.9~3.11（含 torch/torchvision）" }

& $Base -c "import torch, torchvision" 2>$null
if ($LASTEXITCODE -ne 0) {
    throw "基础解释器 $Base 没有可用的 torch/torchvision。请先在该解释器里安装 torch，或改用有 GPU 的机器。"
}

# 2) 创建 venv（复用基础环境的 torch）
if (-not (Test-Path (Join-Path $Venv "Scripts\python.exe"))) {
    Write-Host "[1/4] 创建 venv：$Venv"
    & $Base -m venv --system-site-packages $Venv
} else {
    Write-Host "[1/4] venv 已存在：$Venv"
}
$Py = Join-Path $Venv "Scripts\python.exe"

# 3) 安装项目依赖（numpy 锁 1.26.4，与 torch 2.7 的 ABI 兼容）
Write-Host "[2/4] 升级 pip"
& $Py -m pip install --upgrade pip -i $Index --no-input
if ($LASTEXITCODE -ne 0) { throw "pip 升级失败" }

Write-Host "[3/4] 安装依赖（镜像：$Index）"
& $Py -m pip install --no-input --progress-bar off -i $Index `
    "numpy==1.26.4" `
    "opencv-python==4.10.0.84" `
    "scipy>=1.10" `
    "scikit-learn>=1.3" `
    "pandas>=2.0" `
    "matplotlib>=3.7" `
    "Pillow>=9.5" `
    "pyarrow>=14.0" `
    "pyyaml>=6.0" `
    "tqdm>=4.66" `
    "polars" `
    "requests" `
    "psutil" `
    "py-cpuinfo" `
    "ultralytics>=8.2.0" `
    "sahi>=0.11.36" `
    "onnx>=1.15" `
    "onnxruntime>=1.17"
if ($LASTEXITCODE -ne 0) { throw "依赖安装失败，请检查上面的 pip 输出（网络/镜像/编译错误）" }

# zxing-cpp 是可选依赖：3.0+ 在 Python 3.9 上没有预编译轮子，只装二进制版本，
# 装不上就跳过（二维码解码会自动退回 OpenCV 实现）。
& $Py -m pip install --no-input -i $Index --only-binary=:all: "zxing-cpp" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Warning "zxing-cpp 无当前 Python 的预编译包，已跳过（可选依赖，不影响主流程）"
}

# 4) 自检
Write-Host "[4/4] 自检"
& $Py -c "import torch, torchvision, cv2, numpy, ultralytics, sahi, sklearn, onnxruntime; print(f'torch={torch.__version__} torchvision={torchvision.__version__} cuda={torch.cuda.is_available()}'); print(f'opencv={cv2.__version__} numpy={numpy.__version__} ultralytics={ultralytics.__version__}')"
if ($LASTEXITCODE -ne 0) { throw "自检失败：以上 import 未全部通过" }

Write-Host ""
Write-Host "环境就绪。下一步："
Write-Host "  . .\scripts\env.ps1"
Write-Host "  python scripts\run_audit.py --input data\samples\user_photo_1.png --no-provenance"
Write-Host "  python app\webapp.py --port 7860"

# pip 在解析基础环境依赖时会往 stderr 打无害警告（如 pyodbc），PowerShell 5.1
# 会把原生命令的 stderr 记成 error 记录导致 -File 退出码为 1；自检已通过，显式归零。
exit 0
