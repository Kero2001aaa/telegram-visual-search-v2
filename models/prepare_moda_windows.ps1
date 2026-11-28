[CmdletBinding()]
param(
    [string[]]$TestImages = @()
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot
try {
    $PythonLauncher = Get-Command "py" -ErrorAction SilentlyContinue
    if (-not $PythonLauncher) {
        throw "Python Launcher was not found. Install Python 3.12 and enable the Windows 'py' launcher."
    }

    & py -3.12 --version
    if ($LASTEXITCODE -ne 0) {
        throw "Python 3.12 is required. Install Python 3.12; do not use the ComfyUI Python environment."
    }

    $VenvPath = Join-Path $RepoRoot ".venv-moda"
    $PythonPath = Join-Path $VenvPath "Scripts\python.exe"
    $HfPath = Join-Path $VenvPath "Scripts\hf.exe"
    $WeightsDir = Join-Path $RepoRoot "weights\moda"
    $WeightsPath = Join-Path $WeightsDir "model.safetensors"
    $OnnxPath = Join-Path $WeightsDir "moda-fashion-512d.onnx"

    if (-not (Test-Path $PythonPath)) {
        & py -3.12 -m venv $VenvPath
        if ($LASTEXITCODE -ne 0) { throw "Could not create isolated MODA virtual environment." }
    }

    & $PythonPath -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed." }

    & $PythonPath -m pip install -r (Join-Path $RepoRoot "requirements-models.txt")
    if ($LASTEXITCODE -ne 0) { throw "MODA dependencies installation failed." }

    New-Item -ItemType Directory -Force -Path $WeightsDir | Out-Null
    & $HfPath download "HopitAI/moda-fashion-distilled-512d" "model.safetensors" --revision "5db870476a54eb48b5c24b4e17243c953fd03056" --local-dir $WeightsDir
    if ($LASTEXITCODE -ne 0) { throw "Downloading the pinned MODA checkpoint failed." }

    & $PythonPath (Join-Path $RepoRoot "models\export_moda_onnx.py") --weights $WeightsPath --output $OnnxPath
    if ($LASTEXITCODE -ne 0) { throw "MODA ONNX export failed." }

    $VerifyArgs = @(
        (Join-Path $RepoRoot "models\verify_moda_onnx.py"),
        "--weights", $WeightsPath,
        "--onnx", $OnnxPath
    )
    if ($TestImages.Count -gt 0) {
        $VerifyArgs += "--images"
        foreach ($ImagePath in $TestImages) {
            if (-not (Test-Path $ImagePath -PathType Leaf)) {
                throw "Test image not found: $ImagePath"
            }
            $VerifyArgs += (Resolve-Path $ImagePath).Path
        }
    }

    & $PythonPath @VerifyArgs
    if ($LASTEXITCODE -ne 0) { throw "PyTorch/ONNX parity verification failed." }

    Write-Host ""
    Write-Host "MODA export and parity check completed successfully."
    Write-Host "ONNX: $OnnxPath"
    Write-Host "Manifest: $($OnnxPath).manifest.json"
    Write-Host "Import both files in the app under Models on this laptop."
}
finally {
    Pop-Location
}
