# Resumable training launcher for BitNet-RWKV-7 0.15B.
# Re-running this script after Ctrl-C resumes from the latest rwkv-*.pth checkpoint.
# Pass -Fallback to switch to the smaller 0.07B config (n_embd=512, micro_bsz=4) if the primary OOMs.

param(
    [switch]$Fallback,
    [int]$EpochSteps = 1000,
    [int]$EpochCount = 9999
)

$ErrorActionPreference = "Stop"

# BitNet QAT uses BitLinear (subclass of nn.Linear with STE in forward).
# TorchScript wraps child Linears in RecursiveScriptModule and routes through
# nn.Linear.forward, bypassing BitLinear.forward. Disable JIT when --bitnet 1.
$env:RWKV_JIT_ON = "0"
$env:RWKV_FLOAT_MODE = "bf16"
$env:PYTHONUNBUFFERED = "1"

# Toolchain discovery (CUDA Toolkit + MSVC Build Tools)
if (-not $env:CUDA_HOME) {
    foreach ($v in "v12.8", "v12.9", "v13.0") {
        $cand = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\$v"
        if (Test-Path $cand) { $env:CUDA_HOME = $cand; break }
    }
    if (-not $env:CUDA_HOME -and $env:CUDA_PATH) { $env:CUDA_HOME = $env:CUDA_PATH }
}
if ($env:CUDA_HOME) {
    Write-Host "[env] CUDA_HOME = $env:CUDA_HOME"
    $env:PATH = "$env:CUDA_HOME\bin;" + $env:PATH
} else {
    Write-Host "[env] WARNING: CUDA_HOME not set and toolkit not found"
}

# vswhere -> MSVC environment
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (Test-Path $vswhere) {
    $vsInstall = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
    if ($vsInstall) {
        $vcvars = "$vsInstall\VC\Auxiliary\Build\vcvars64.bat"
        if (Test-Path $vcvars) {
            Write-Host "[env] Loading MSVC env from $vcvars"
            $envLines = & cmd /c "`"$vcvars`" >nul 2>&1 && set"
            foreach ($line in $envLines) {
                if ($line -match "^([^=]+)=(.*)$") {
                    [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2])
                }
            }
        }
    }
}

$ProjRoot = "D:\fun side project\bitnet rwkv"
$RWKVRoot = "$ProjRoot\RWKV-LM-main\RWKV-LM-main\RWKV-v5"
$DataPrefix = "$ProjRoot\dataset\train"
$ArgsFile = "$ProjRoot\dataset\training_args.txt"

if ($Fallback) {
    $RunName = "bitnet-rwkv7-70m"
    $NEmbd = 512
    $MicroBsz = 4
    $LrInit = 8e-4
} else {
    $RunName = "bitnet-rwkv7-150m"
    $NEmbd = 768
    $MicroBsz = 2
    $LrInit = 6e-4
}
$OutDir = "$ProjRoot\out\$RunName"

if (-not (Test-Path "$DataPrefix.bin") -or -not (Test-Path "$DataPrefix.idx")) {
    Write-Host "ERROR: training data not found at $DataPrefix.bin / .idx"
    Write-Host "Run: python tools\parquet_to_binidx.py"
    exit 1
}
if (-not (Test-Path $ArgsFile)) {
    Write-Host "ERROR: $ArgsFile missing. Run tools\parquet_to_binidx.py first."
    exit 1
}
$DataArgsLine = (Get-Content $ArgsFile -Raw).Trim()
$DataArgs = $DataArgsLine -split '\s+'

New-Item -Force -ItemType Directory $OutDir | Out-Null

$ckpts = Get-ChildItem $OutDir -Filter "rwkv-*.pth" -ErrorAction SilentlyContinue
$ResumeArgs = @()
if ($ckpts) {
    $nums = $ckpts | ForEach-Object {
        if ($_.BaseName -match "^rwkv-(\d+)$") { [int]$Matches[1] }
    } | Where-Object { $_ -ne $null }
    if ($nums) {
        $maxN = ($nums | Measure-Object -Maximum).Maximum
        $ResumeArgs = @("--load_model", "$OutDir\rwkv-$maxN.pth", "--epoch_begin", ($maxN + 1).ToString())
        Write-Host "[resume] Continuing from rwkv-$maxN.pth at epoch $($maxN + 1)"
    }
}
if (-not $ResumeArgs) {
    Write-Host "[fresh] No checkpoint found; starting from scratch in $OutDir"
}

Set-Location $RWKVRoot

$BaseArgs = @(
    "train.py",
    "--proj_dir", $OutDir,
    "--data_file", $DataPrefix,
    "--data_type", "binidx",
    "--vocab_size", "65536",
    "--my_testing", "x070",
    "--n_layer", "12",
    "--n_embd", "$NEmbd",
    "--head_size_a", "64",
    "--micro_bsz", "$MicroBsz",
    "--epoch_steps", "$EpochSteps",
    "--epoch_count", "$EpochCount",
    "--epoch_save", "1",
    "--lr_init", "$LrInit",
    "--lr_final", "6e-5",
    "--warmup_steps", "10",
    "--beta1", "0.9",
    "--beta2", "0.99",
    "--adam_eps", "1e-18",
    "--grad_cp", "1",
    "--weight_decay", "0.1",
    "--accelerator", "gpu",
    "--devices", "1",
    "--precision", "bf16",
    "--strategy", "auto",
    "--bitnet", "1",
    "--torch_compile", "1"
)

$AllArgs = $BaseArgs + $DataArgs + $ResumeArgs
Write-Host "Launching: python $($AllArgs -join ' ')"
& python @AllArgs
