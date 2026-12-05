"""Load Intel DLLs from an explicitly selected overlay before importing PyTorch."""
import ctypes
import os
import sys
from pathlib import Path


OVERLAY = os.environ.get("FRUIT_XPU_RUNTIME")
if OVERLAY and sys.platform == "win32":
    root = Path(OVERLAY).resolve(strict=True)
    folders = (root / "Library" / "bin", root / "bin")
    dll_directories = [os.add_dll_directory(str(folder)) for folder in folders if folder.is_dir()]
    os.environ["PATH"] = os.pathsep.join([*(str(folder) for folder in folders), os.environ.get("PATH", "")])
    libraries = []
    for name in ("libmmd.dll", "svml_dispmd.dll", "umf.dll", "ur_loader.dll", "sycl8.dll"):
        dll = next((folder / name for folder in folders if (folder / name).is_file()), None)
        if dll is None and name in ("ur_loader.dll", "sycl8.dll"):
            raise FileNotFoundError(f"Missing {name} in the selected XPU overlay: {root}")
        if dll is not None:
            libraries.append(ctypes.WinDLL(str(dll), winmode=0x1100))
