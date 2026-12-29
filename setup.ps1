param(
    [switch]$Lite,
    [switch]$CpuOnly,
    [string]$PythonBin = "python"
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$ModelTag = "v2.1-ensemble"
$ModelRepo = "Ryansyl/monopoly-deal-arena"

if (-not (Get-Command $PythonBin -ErrorAction SilentlyContinue)) {
    if (Get-Command "py" -ErrorAction SilentlyContinue) {
        $PythonBin = "py"
    } else {
        Write-Error "Python 3.10+ not found on PATH. Install Python from https://www.python.org/downloads/ and re-run .\setup.ps1."
        exit 1
    }
}

Write-Host "[1/4] Creating virtual environment (.venv) with $PythonBin..."
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    & $PythonBin -m venv .venv
}
$VenvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

Write-Host "[2/4] Installing runtime dependencies (numpy, torch)..."
& $VenvPy -m pip install --upgrade pip | Out-Null
& $VenvPy -m pip install "numpy>=1.24.0"

$HasNvidia = (-not $CpuOnly) -and ($null -ne (Get-Command "nvidia-smi" -ErrorAction SilentlyContinue))
if ($HasNvidia) {
    $GpuName = ""
    try { $GpuName = (& nvidia-smi --query-gpu=name --format=csv,noheader | Select-Object -First 1).Trim() } catch {}
    Write-Host "  Detected NVIDIA GPU ($GpuName) — installing CUDA-enabled PyTorch..."
    # cu128 supports RTX 50-series (Blackwell) as well as RTX 40/30/20 series; fallback to cu124 if unavailable.
    $TorchIdx = "https://download.pytorch.org/whl/cu128"
    & $VenvPy -m pip install torch --index-url $TorchIdx
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  Falling back to PyTorch cu124 wheels..."
        & $VenvPy -m pip install torch --index-url "https://download.pytorch.org/whl/cu124"
    }
} else {
    Write-Host "  Installing CPU PyTorch (pass no -CpuOnly on an NVIDIA GPU machine for CUDA acceleration)..."
    & $VenvPy -m pip install "torch>=2.2.0"
}

Write-Host "[3/4] Compiling C++17 EPIMC extension (mcts_cpp\mcts_ext.pyd)..."
& $VenvPy mcts_cpp\setup_mcts.py
if ($LASTEXITCODE -ne 0) {
    Write-Error "Failed to compile mcts_cpp\mcts_ext.pyd. Ensure Microsoft C++ Build Tools (VS 2022) are installed."
    exit 1
}

function Download-AndVerify {
    param(
        [string]$FileName,
        [string]$ExpectedSha,
        [string]$Label
    )
    $Dst = Join-Path "models" $FileName
    $Tmp = "$Dst.tmp"
    $Url = "https://github.com/$ModelRepo/releases/download/$ModelTag/$FileName"

    if (-not (Test-Path $Dst)) {
        Write-Host "  Downloading $Label ($FileName) from GitHub Release ($ModelTag)..."
        $Downloaded = $false
        if (Get-Command "curl.exe" -ErrorAction SilentlyContinue) {
            & curl.exe -fL --progress-bar $Url -o $Tmp
            if ($LASTEXITCODE -eq 0 -and (Test-Path $Tmp)) {
                Move-Item -Force $Tmp $Dst
                $Downloaded = $true
            } else {
                Remove-Item -Force $Tmp -ErrorAction SilentlyContinue
            }
        }
        if (-not $Downloaded) {
            try {
                Invoke-WebRequest -Uri $Url -OutFile $Tmp -UseBasicParsing
                Move-Item -Force $Tmp $Dst
                $Downloaded = $true
            } catch {
                Remove-Item -Force $Tmp -ErrorAction SilentlyContinue
            }
        }
        if (-not $Downloaded) {
            if (Get-Command "gh" -ErrorAction SilentlyContinue) {
                Write-Host "  Direct download failed; trying GitHub CLI (gh)..."
                & gh release download $ModelTag -R $ModelRepo -p $FileName -D models
                if ($LASTEXITCODE -eq 0 -and (Test-Path $Dst)) {
                    $Downloaded = $true
                }
            }
        }
        if (-not $Downloaded) {
            Write-Error "Could not download $Dst. Check your internet connection (or run 'gh auth login' if the repo is private)."
            exit 1
        }
    }

    $ActualSha = (Get-FileHash -Path $Dst -Algorithm SHA256).Hash.ToLower()
    if ($ActualSha -ne $ExpectedSha) {
        Write-Error "SHA-256 mismatch for $Dst!`n  Expected: $ExpectedSha`n  Got:      $ActualSha`nDelete $Dst and re-run .\setup.ps1."
        exit 1
    }
    Write-Host "  Verified $Dst (sha256 OK)."
}

New-Item -ItemType Directory -Force -Path "models" | Out-Null
if ($Lite) {
    Write-Host "[4/4] Checking single-model weights (-Lite mode, ~353 MB)..."
    Download-AndVerify "xl30_xxl_c3_klppo.pt" "162d69fe8ace45bd25f4d94b430a489a30d4a44f1dceb0c402a72cffe5f2b480" "XL30-XXL-C3-KLPPO (353 MB)"
} else {
    Write-Host "[4/4] Checking Fair 4M-C3-KLPPO Ensemble weights (4 models, ~941 MB total)..."
    Download-AndVerify "xl30_xxl_c3_klppo.pt" "162d69fe8ace45bd25f4d94b430a489a30d4a44f1dceb0c402a72cffe5f2b480" "XL30-XXL-C3-KLPPO (353 MB)"
    Download-AndVerify "xl26.pt" "1c0caa0f113a68f2b0d055b1c71a078fc5bce28382398cc737b9acc5f5c96448" "XL26 Ensemble Member (196 MB)"
    Download-AndVerify "xl27.pt" "171e99637b5a3b53073d22514dffcecac09e8dd73bf9da15581f0c8b023f1a23" "XL27 Ensemble Member (196 MB)"
    Download-AndVerify "xl29.pt" "631f9444da4538fae04b9d647fd308748c94534bb18a87a8a5e98a20aaefdb86" "XL29-EMA Ensemble Member (196 MB)"
}

Write-Host ""
Write-Host "Detected accelerator:"
& $VenvPy -c "import torch; print('  CUDA:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no (CPU mode)')"
Write-Host ""
Write-Host "Setup complete! Start the 1v1 Monopoly Deal Arena with:"
Write-Host "  .\run.ps1"
Write-Host "Then open http://localhost:8180/ in your browser."
