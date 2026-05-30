"""Detect and load Windows CUDA + MSVC toolchain into os.environ.

Used by launch_train.py and tools/sanity_check.py so they can be invoked
directly with `python <script>` without a PowerShell wrapper.
"""

import os
import subprocess
from pathlib import Path


def find_cuda_home() -> str | None:
    if os.environ.get("CUDA_HOME"):
        return os.environ["CUDA_HOME"]
    if os.environ.get("CUDA_PATH"):
        return os.environ["CUDA_PATH"]
    for ver in ("v12.8", "v12.9", "v13.0"):
        cand = Path(f"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/{ver}")
        if cand.is_dir():
            return str(cand)
    return None


def find_msvc_install() -> str | None:
    vswhere = Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)")) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if not vswhere.is_file():
        return None
    try:
        out = subprocess.check_output(
            [str(vswhere), "-latest", "-products", "*",
             "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
             "-property", "installationPath"],
            text=True,
        ).strip()
        return out or None
    except subprocess.CalledProcessError:
        return None


def load_msvc_env(vs_install: str) -> bool:
    vcvars = Path(vs_install) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    if not vcvars.is_file():
        return False
    # Use a temp wrapper batch file because chaining vcvars64.bat with `set` via
    # cmd /c "..." has reliability issues when the path contains spaces+parens.
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".bat", delete=False, mode="w", encoding="ascii") as f:
        f.write(f'@echo off\r\ncall "{vcvars}"\r\nif errorlevel 1 exit /b 1\r\nset\r\n')
        wrapper = f.name
    try:
        result = subprocess.run(
            ["cmd", "/c", wrapper],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if result.returncode != 0:
            return False
        for line in result.stdout.splitlines():
            if "=" in line and not line.startswith("="):
                k, _, v = line.partition("=")
                if k and k.replace("_", "").replace("(", "").replace(")", "").isalnum():
                    os.environ[k] = v
        return True
    finally:
        try: os.unlink(wrapper)
        except OSError: pass


def setup(verbose: bool = True) -> None:
    cuda_home = find_cuda_home()
    if cuda_home:
        os.environ["CUDA_HOME"] = cuda_home
        os.environ["PATH"] = f"{cuda_home}\\bin{os.pathsep}" + os.environ.get("PATH", "")
        if verbose:
            print(f"[env] CUDA_HOME = {cuda_home}")
    elif verbose:
        print("[env] WARNING: CUDA_HOME not found; install CUDA Toolkit 12.8")

    vs_install = find_msvc_install()
    if vs_install and load_msvc_env(vs_install):
        if verbose:
            print(f"[env] MSVC env loaded from {vs_install}")
    elif verbose:
        print("[env] WARNING: MSVC C++ toolchain not found via vswhere")
