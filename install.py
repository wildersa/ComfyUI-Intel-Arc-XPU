"""ComfyUI Manager / CLI installer for ComfyUI-Intel-Arc-XPU (v0.2.11)."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple


TAG_NAME = "v0.2.11"
REPO_SLUG = "wildersa/ComfyUI-Intel-Arc-XPU"
RELEASE_BASE_URL = f"https://github.com/{REPO_SLUG}/releases/download/{TAG_NAME}"

TARGET_TORCH_PREFIX = "2.13.0+xpu"
TARGET_PY_VERSION = (3, 13)

OFFICIAL_PACKAGES: Tuple[Tuple[str, str], ...] = (
    ("comfy-aimdo", "0.6.0"),
    ("comfy-kitchen", "0.2.41"),
)

WHEEL_SPECS: Tuple[Tuple[str, str, str, str], ...] = (
    (
        "omni-xpu-kernel",
        "0.2.0b4+torch213.bmg",
        "omni_xpu_kernel-0.2.0b4+torch213.bmg-cp313-cp313-win_amd64.whl",
        "bb2c36574d9a807dcca4ecf24d270bc90546e0f510e91212c0ced99caf679f19",
    ),
    (
        "comfy-kitchen-xpu-runtime",
        "0.2.41",
        "comfy_kitchen_xpu_runtime-0.2.41-py3-none-any.whl",
        "311aa5d248c02cf1c6763e7eb867a09751c8966ee184553bbfc47a0a3b184a54",
    ),
    (
        "comfy-aimdo-xpu-runtime",
        "0.6.0",
        "comfy_aimdo_xpu_runtime-0.6.0-cp39-abi3-win_amd64.whl",
        "1a6b55ee314cf71e6fe2260471068d364ba6073cc369a5dc42b9cd606fbc7cc9",
    ),
)

EXPECTED_INSTALLED_ARTIFACTS: Dict[str, Tuple[str, str]] = {
    "comfy-kitchen-xpu-runtime": (
        "comfy_kitchen_xpu_runtime/provider.json",
        "5952a7012977256e08d0d2c9bb9cd783326a0abf3f1ca02ed274df7f562dd8fb",
    ),
    "comfy-aimdo-xpu-runtime": (
        "comfy_aimdo_xpu_runtime/_vendor/comfy_aimdo/aimdo_xpu.dll",
        "a7e894fad256d409680f71ae9e1a9290d2f328b38781aba73dbadcedd8816f5f",
    ),
}


def parse_sha256sums(sums_path: Path) -> Dict[str, str]:
    """Parse SHA256SUMS.txt into a {filename: lowercase_sha256} mapping."""
    hashes: Dict[str, str] = {}
    if not sums_path.is_file():
        return hashes
    for raw_line in sums_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        digest = parts[0].lower()
        filename = parts[-1].lstrip("*")
        if len(digest) == 64:
            hashes[filename] = digest
    return hashes


def resolve_expected_hashes(repo_dir: Path) -> Dict[str, str]:
    """Load expected wheel SHA-256 hashes from SHA256SUMS.txt with built-in fallback."""
    expected = {filename: sha for _, _, filename, sha in WHEEL_SPECS}
    file_hashes = parse_sha256sums(repo_dir / "SHA256SUMS.txt")
    for filename, sha in file_hashes.items():
        if filename in expected and sha != expected[filename]:
            raise RuntimeError(
                f"SHA256SUMS.txt mismatch for {filename}: "
                f"expected {expected[filename]}, found {sha}"
            )
        expected[filename] = sha
    return expected


def compute_sha256(file_path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def verify_sha256(file_path: Path, expected_sha256: str) -> None:
    """Verify file SHA-256 digest and raise RuntimeError on mismatch."""
    actual = compute_sha256(file_path)
    if actual != expected_sha256.lower():
        raise RuntimeError(
            f"SHA-256 verification failed for {file_path.name}: "
            f"expected {expected_sha256.lower()}, got {actual}"
        )


def get_installed_version(dist_name: str) -> Optional[str]:
    """Return installed distribution version via importlib.metadata, or None."""
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def get_installed_artifact_sha256(dist_name: str, rel_path: str) -> Optional[str]:
    """Return lowercase SHA-256 of an installed distribution file, or None."""
    try:
        located = importlib.metadata.distribution(dist_name).locate_file(rel_path)
        if located is None:
            return None
        artifact_path = Path(os.fspath(located))
        if not artifact_path.is_file():
            return None
        return compute_sha256(artifact_path)
    except (importlib.metadata.PackageNotFoundError, OSError, TypeError, ValueError):
        return None


def get_torch_version() -> Optional[str]:
    """Return installed PyTorch version without importing torch if possible."""
    ver = get_installed_version("torch")
    if ver:
        return ver
    try:
        import torch  # noqa: WPS433

        return str(getattr(torch, "__version__", ""))
    except Exception:
        return None


def check_environment(
    *,
    plat: Optional[str] = None,
    py_ver: Optional[Tuple[int, int]] = None,
    ptr_bytes: Optional[int] = None,
    torch_ver: Optional[str] = None,
) -> Tuple[bool, str]:
    """Verify Windows x64, Python 3.13, and torch==2.13.0+xpu."""
    plat = sys.platform if plat is None else plat
    py_ver = sys.version_info[:2] if py_ver is None else py_ver
    ptr_bytes = struct.calcsize("P") if ptr_bytes is None else ptr_bytes

    if plat != "win32" or ptr_bytes != 8:
        return (
            False,
            f"CONFLICT: Windows x64 is required (detected platform={plat!r}, "
            f"arch={platform.machine()!r}, {ptr_bytes * 8}-bit). "
            f"Refusing to install XPU binaries.",
        )

    if py_ver != TARGET_PY_VERSION:
        return (
            False,
            f"CONFLICT: Python 3.13 (cp313) is required for bundled XPU binaries; "
            f"detected Python {py_ver[0]}.{py_ver[1]}. "
            f"Refusing to install XPU binaries.",
        )

    if torch_ver is None:
        torch_ver = get_torch_version()
    if not torch_ver or not torch_ver.startswith(TARGET_TORCH_PREFIX):
        return (
            False,
            f"CONFLICT: PyTorch {TARGET_TORCH_PREFIX} is required "
            f"(detected torch={torch_ver!r}). "
            f"Refusing to install XPU binaries to avoid breaking your environment.\n"
            f"Install PyTorch {TARGET_TORCH_PREFIX} first with:\n"
            f'  "{sys.executable}" -m pip install --upgrade '
            f"torch==2.13.0+xpu torchvision==0.28.0+xpu "
            f"--index-url https://download.pytorch.org/whl/xpu",
        )

    return True, f"Environment OK: Windows x64, Python 3.13, torch=={torch_ver}"


def plan_installations(
    installed_versions: Optional[Dict[str, Optional[str]]] = None,
    installed_artifact_hashes: Optional[Dict[str, Optional[str]]] = None,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str, str]]]:
    """Return (official_packages_to_install, wheels_to_install)."""
    def _current(name: str) -> Optional[str]:
        if installed_versions is not None:
            return installed_versions.get(name)
        return get_installed_version(name)

    def _current_artifact(name: str, rel_path: str) -> Optional[str]:
        if installed_artifact_hashes is not None:
            digest = installed_artifact_hashes.get(name)
            return digest.lower() if isinstance(digest, str) else None
        if installed_versions is not None:
            return None
        return get_installed_artifact_sha256(name, rel_path)

    official_needed: List[Tuple[str, str]] = []
    for dist_name, target_ver in OFFICIAL_PACKAGES:
        if _current(dist_name) != target_ver:
            official_needed.append((dist_name, target_ver))

    wheels_needed: List[Tuple[str, str, str]] = []
    for dist_name, target_ver, filename, _ in WHEEL_SPECS:
        if _current(dist_name) != target_ver:
            wheels_needed.append((dist_name, target_ver, filename))
            continue
        artifact_spec = EXPECTED_INSTALLED_ARTIFACTS.get(dist_name)
        if artifact_spec is not None and (
            installed_artifact_hashes is not None or installed_versions is None
        ):
            rel_path, expected_sha = artifact_spec
            if _current_artifact(dist_name, rel_path) != expected_sha.lower():
                wheels_needed.append((dist_name, target_ver, filename))

    return official_needed, wheels_needed


def find_uv_executable(python_exe: Path) -> Optional[str]:
    """Locate uv executable if available alongside Python or on PATH."""
    candidates = [
        python_exe.with_name("uv.exe"),
        python_exe.parent.parent.parent / "standalone-env" / "uv.exe",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    which_uv = shutil.which("uv")
    return which_uv


def build_install_command(
    targets: List[str],
    *,
    python_exe: Optional[str] = None,
    uv_exe: Optional[str] = None,
    force_reinstall: bool = False,
) -> List[str]:
    """Build uv pip or python -m pip install command with --no-deps."""
    py = python_exe or sys.executable
    if uv_exe:
        cmd = [uv_exe, "pip", "install", "--python", py, "--no-deps"]
        if force_reinstall:
            cmd.append("--reinstall")
        cmd.extend(targets)
        return cmd
    cmd = [py, "-m", "pip", "install", "--no-deps"]
    if force_reinstall:
        cmd.append("--force-reinstall")
    cmd.extend(targets)
    return cmd


def download_file(url: str, dest_path: Path) -> None:
    """Download a release asset to dest_path atomically."""
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "ComfyUI-Intel-Arc-XPU-Installer/0.2.11"},
    )
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)
        tmp_path.replace(dest_path)
    except urllib.error.URLError as exc:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to download {url}: {exc}") from exc


def obtain_wheel(
    filename: str,
    expected_sha256: str,
    local_wheels_dir: Path,
    temp_dir: Path,
) -> Path:
    """Resolve wheel from local wheels/ directory or download from GitHub Release."""
    local_path = local_wheels_dir / filename
    if local_path.is_file():
        print(f"[ComfyUI-Intel-Arc-XPU] Using local wheel: {local_path}")
        verify_sha256(local_path, expected_sha256)
        return local_path

    url = f"{RELEASE_BASE_URL}/{filename}"
    dest_path = temp_dir / filename
    print(f"[ComfyUI-Intel-Arc-XPU] Downloading {url} ...")
    download_file(url, dest_path)
    verify_sha256(dest_path, expected_sha256)
    print(f"[ComfyUI-Intel-Arc-XPU] Verified SHA-256 for {filename}")
    return dest_path


def print_post_install_reminders(custom_nodes_dir: Optional[Path] = None) -> None:
    """Print Windows configuration reminders."""
    print("")
    print("=== ComfyUI-Intel-Arc-XPU Setup Notes ===")
    print("1. Recommended ComfyUI launch flags (unlocks Windows DynamicVRAM + host RAM staging):")
    print("   --enable-dynamic-vram --reserve-vram 1   # secondary/compute-only GPU")
    print("   --enable-dynamic-vram --reserve-vram 2   # primary GPU driving a display")
    print("   (Kernels & quantization still run without this flag, but DynamicVRAM prevents XPU OOM on heavy models.)")
    print("2. Optional Attention Backend (recommended for Intel Arc BMG):")
    print("   Windows defaults to PyTorch SDPA for stability.")
    print("   Set OMNI_ATTN_BACKEND=cute to enable CUTLASS-SYCL CUTE attention.")
    if custom_nodes_dir is not None:
        conflict = custom_nodes_dir / "comfyui-xpu-backend"
        if conflict.exists():
            print(
                f"3. WARNING: Conflicting custom node detected at {conflict}. "
                "Remove or disable comfyui-xpu-backend so it does not conflict with OmniXPU."
            )
            return
    print("3. Conflict check:")
    print("   Avoid keeping custom_nodes/comfyui-xpu-backend alongside this extension.")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="ComfyUI-Intel-Arc-XPU v0.2.11 installer")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate environment and print planned actions without installing.",
    )
    args = parser.parse_args(argv)

    repo_dir = Path(__file__).resolve().parent
    ok, msg = check_environment()
    print(f"[ComfyUI-Intel-Arc-XPU] {msg}")
    if not ok:
        print(
            "[ComfyUI-Intel-Arc-XPU] Exiting cleanly without modifying your environment."
        )
        return 0

    expected_hashes = resolve_expected_hashes(repo_dir)
    official_needed, wheels_needed = plan_installations()

    if not official_needed and not wheels_needed:
        print(
            "[ComfyUI-Intel-Arc-XPU] All target packages (comfy-aimdo==0.6.0, "
            "comfy-kitchen==0.2.41, omni-xpu-kernel==0.2.0b4+torch213.bmg, "
            "comfy-kitchen-xpu-runtime==0.2.41, comfy-aimdo-xpu-runtime==0.6.0) "
            "are already installed; skipping reinstall."
        )
        print_post_install_reminders(repo_dir.parent)
        return 0

    uv_exe = find_uv_executable(Path(sys.executable))
    local_wheels_dir = repo_dir / "wheels"

    print("[ComfyUI-Intel-Arc-XPU] Planned installs:")
    realigning_kitchen = False
    for dist_name, target_ver in official_needed:
        cur_ver = get_installed_version(dist_name)
        if dist_name == "comfy-kitchen" and cur_ver and cur_ver != target_ver:
            realigning_kitchen = True
            print(
                f"  - {dist_name}=={target_ver} (current: {cur_ver}; aligning back "
                f"to {target_ver} for comfy-kitchen-xpu-runtime compatibility)"
            )
        else:
            print(f"  - {dist_name}=={target_ver}")
    for dist_name, target_ver, filename in wheels_needed:
        source = "local wheels/" if (local_wheels_dir / filename).is_file() else RELEASE_BASE_URL
        note = ""
        if get_installed_version(dist_name) == target_ver and dist_name in EXPECTED_INSTALLED_ARTIFACTS:
            rel_path, _ = EXPECTED_INSTALLED_ARTIFACTS[dist_name]
            note = " [outdated native DLL]" if rel_path.endswith(".dll") else " [outdated wheel artifact]"
        print(f"  - {dist_name}=={target_ver}{note} ({filename} from {source})")

    if args.dry_run:
        if realigning_kitchen:
            print(
                "[ComfyUI-Intel-Arc-XPU] Note: ComfyUI v0.47+ upgrades comfy-kitchen to 0.2.42, "
                "which comfy-kitchen-xpu-runtime does not accept yet. Running install.py will "
                "align comfy-kitchen back to 0.2.41 (--no-deps)."
            )
        print("[ComfyUI-Intel-Arc-XPU] Dry run complete; no changes made.")
        print_post_install_reminders(repo_dir.parent)
        return 0

    if official_needed:
        pkg_specs = [f"{name}=={ver}" for name, ver in official_needed]
        need_force = any(get_installed_version(name) is not None for name, _ in official_needed)
        cmd = build_install_command(
            pkg_specs,
            python_exe=sys.executable,
            uv_exe=uv_exe,
            force_reinstall=need_force,
        )
        print(f"[ComfyUI-Intel-Arc-XPU] Running: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        if realigning_kitchen:
            print(
                "[ComfyUI-Intel-Arc-XPU] Aligned comfy-kitchen back to 0.2.41. "
                "Ignore ComfyUI's startup '0.2.41 < 0.2.42' warning until upstream syncs 0.2.42; "
                "re-run install.py / install.ps1 if a later 'pip install -r requirements.txt' updates it."
            )

    if wheels_needed:
        with tempfile.TemporaryDirectory(prefix="omnixpu_wheels_") as tmp:
            temp_dir = Path(tmp)
            wheel_paths: List[str] = []
            need_force = any(
                get_installed_version(dist_name) is not None
                for dist_name, _, _ in wheels_needed
            )
            for _, _, filename in wheels_needed:
                whl = obtain_wheel(
                    filename,
                    expected_hashes[filename],
                    local_wheels_dir,
                    temp_dir,
                )
                wheel_paths.append(str(whl))
            cmd = build_install_command(
                wheel_paths,
                python_exe=sys.executable,
                uv_exe=uv_exe,
                force_reinstall=need_force,
            )
            print(f"[ComfyUI-Intel-Arc-XPU] Running: {' '.join(cmd)}")
            try:
                subprocess.run(cmd, check=True)
            except subprocess.CalledProcessError as exc:
                aimdo_entry = next(
                    ((d, v, f) for d, v, f in wheels_needed if d == "comfy-aimdo-xpu-runtime"),
                    None,
                )
                if need_force and aimdo_entry is not None:
                    _, _, aimdo_filename = aimdo_entry
                    aimdo_local = local_wheels_dir / aimdo_filename
                    aimdo_target = (
                        str(aimdo_local)
                        if aimdo_local.is_file()
                        else f"{RELEASE_BASE_URL}/{aimdo_filename}"
                    )
                    print(
                        "[ComfyUI-Intel-Arc-XPU] WARNING: Wheel reinstall failed "
                        f"(exit code {exc.returncode}). On Windows, aimdo_xpu.dll is "
                        "likely locked by a running ComfyUI process."
                    )
                    print(
                        "[ComfyUI-Intel-Arc-XPU] Recovery steps:\n"
                        "  1. Close ComfyUI / Comfy Desktop completely.\n"
                        f'  2. Run "{repo_dir / "install.ps1"}" or:\n'
                        f'     "{sys.executable}" -m pip install --force-reinstall --no-deps "{aimdo_target}"'
                    )
                    return 1
                raise

    print_post_install_reminders(repo_dir.parent)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
