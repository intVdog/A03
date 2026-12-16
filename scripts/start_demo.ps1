# 一键启动 Web 演示：检测/启动 7860 端口服务，然后打开浏览器。
#
#   powershell -ExecutionPolicy Bypass -File scripts\start_demo.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\start_demo.ps1 -NoBrowser

param([switch]$NoBrowser)

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $Root
$Py = Join-Path $Root "env\venv\Scripts\python.exe"
$Url = "http://127.0.0.1:7860"

if (-not (Test-Path $Py)) {
    throw "运行环境不存在。请先执行：powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1"
}

$env:PATH = "$(Join-Path $Root 'env\venv\Scripts');$env:PATH"
$env:PYTHONPATH = "$Root\src;$Root"
$env:PYTHONIOENCODING = "utf-8"

function Test-Health {
    try {
        $r = Invoke-RestMethod "$Url/api/health" -TimeoutSec 2
        return [bool]$r.ok
    } catch {
        return $false
    }
}

if (-not (Test-Health)) {
    Write-Host "启动演示服务（首次加载模型约 5~15 秒）..."
    Start-Process -FilePath $Py -ArgumentList @("app\webapp.py", "--port", "7860") `
        -WorkingDirectory $Root -WindowStyle Normal

    $ok = $false
    for ($i = 0; $i -lt 120; $i++) {
        Start-Sleep -Milliseconds 500
        if (Test-Health) { $ok = $true; break }
    }
    if (-not $ok) {
        throw "服务启动失败：7860 端口可能被占用，或模型加载报错（看新开的 python 窗口）"
    }
}

if (-not $NoBrowser) { Start-Process $Url }

Write-Host ""
Write-Host "演示地址：$Url"
Write-Host "停止服务：关掉标题为 webapp.py 的黑色控制台窗口即可"
