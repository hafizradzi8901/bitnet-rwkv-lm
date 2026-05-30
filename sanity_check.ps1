# End-to-end sanity check wrapper: loads CUDA + MSVC env, then runs the Python sanity script.
# Use this AFTER MSVC Build Tools and CUDA Toolkit 12.8 are installed.

param(
    [int]$Bitnet = 1,
    [int]$Compile = 0,
    [int]$NLayer = 2,
    [int]$NEmbd = 256,
    [int]$CtxLen = 64,
    [int]$MicroBsz = 1
)

$ErrorActionPreference = "Stop"

$ProjRoot = "D:\fun side project\bitnet rwkv"

# BitLinear's STE is incompatible with torch.jit.ScriptModule (it wraps children
# in RecursiveScriptModule, which calls nn.Linear's forward instead of BitLinear's).
# Force JIT off whenever we're running with --bitnet 1.
if ($Bitnet -eq 1) {
    $env:RWKV_JIT_ON = "0"
} else {
    $env:RWKV_JIT_ON = "1"
}
$env:RWKV_FLOAT_MODE = "bf16"
$env:PYTHONUNBUFFERED = "1"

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
    Write-Host "[env] WARNING: CUDA_HOME not set; install CUDA Toolkit 12.8 first"
}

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
        } else {
            Write-Host "[env] WARNING: vcvars64.bat missing; install MSVC Build Tools with C++ workload"
        }
    } else {
        Write-Host "[env] WARNING: VS C++ tools not found via vswhere"
    }
} else {
    Write-Host "[env] WARNING: vswhere.exe not found; install Visual Studio Build Tools 2022"
}

Write-Host ""
Write-Host "Running Python sanity check..."
python "$ProjRoot\tools\sanity_check.py" `
    --bitnet $Bitnet `
    --compile $Compile `
    --n_layer $NLayer `
    --n_embd $NEmbd `
    --ctx_len $CtxLen `
    --micro_bsz $MicroBsz
