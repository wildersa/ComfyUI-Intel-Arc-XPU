# ComfyUI-Intel-Arc-XPU

**Plug-and-play GPU acceleration and smart VRAM/RAM memory management for ComfyUI on Intel Arc graphics cards (Windows).**

`ComfyUI-Intel-Arc-XPU` is a standard ComfyUI custom-node extension (**zero core ComfyUI files modified**) packaged with prebuilt Windows Intel GPU runtimes (`omni_xpu_kernel`, `comfy-kitchen` XPU backend, and Intel `CUTE` attention), Windows `DynamicVRAM` (`comfy-aimdo` XPU support), model-specific adapters, and an `OmniXPU Status` diagnostic node—with no manual compiling required. *(Note: **"XPU"** is simply Intel's name for GPU acceleration in PyTorch, just like **CUDA** is for NVIDIA.)*

### What it solves
Out of the box, ComfyUI on Windows ships without Intel's native compute kernels or `DynamicVRAM` host-RAM weight staging—so heavy workflows either fall back to slow emulation or crash with `out of memory`. Installing `ComfyUI-Intel-Arc-XPU` gives you:
- **Much faster generation (up to ~3×–12× speedups in tested workflows):** runs native Intel Arc kernels (`SDP`, norms, rotary, `INT8`, `ConvRot`, `W4A8`, `FP8`, and optional `CUTE` FMHA) instead of generic fallbacks.
- **Run large image & video models without Out-of-Memory crashes:** enables Windows `DynamicVRAM` with host-RAM weight staging so `~20 GB` class models (`LTX-2.5`, `WAN 2.2`, `MiniMax H3`, `FLUX`, `Qwen Image`) stay usable without OOM.
- **Non-invasive drop-in safety:** automatically disables itself cleanly if Python/PyTorch versions don't match (`CONFLICT:` guard) and falls back cleanly across ComfyUI updates.

> [!IMPORTANT]
> **Hardware & Compatibility Scope (Experimental):** Developed and hardware-validated primarily on **Windows 11 x64** with **Intel Arc Pro B70 (`32 GB`, Battlemage / `bmg`)** running **Python `3.13`** and **`torch==2.13.0+xpu`**. Other Intel Arc cards (`B580`, `B50`, `B60`, Alchemist, or iGPUs) and other versions include defensive multi-GPU memory guards, but are not hardware-validated here—stability and speed outside the tested setup are not guaranteed. If you hit an issue, feel free to open a GitHub issue with your GPU/driver/PyTorch versions and a reproducible example.

> [!NOTE]
> **Your workflow also matters:** even with acceleration installed, workflows imported from NVIDIA setups should avoid CUDA-only custom nodes or NVIDIA-specific `fp8` defaults so they actually use the fast Intel GPU path. See **[Section 6 — Workflow Compatibility](#6-workflow-compatibility-using-the-xpu-kernels)** and [`WORKFLOW_COMPATIBILITY.md`](./WORKFLOW_COMPATIBILITY.md).

---

## 1. Benchmarks & Telemetry

Measured on **Windows 11 (`Intel Arc Pro B70`, `32 GB`, `torch==2.13.0+xpu`)** comparing **Stock ComfyUI (OOTB)** (out-of-the-box, no extension, `DynamicVRAM` off) against **`ComfyUI-Intel-Arc-XPU`** (`--enable-dynamic-vram`):

| Model | Config | Stock ComfyUI (OOTB) | With Extension (`torch`) | With Extension (`cute`) |
| --- | --- | --- | --- | --- |
| **`MOSS-Image`** | `int8_convrot` + `W4A8`, `25` steps | `375.28s` cold · `50.75s` warm | `103.45s` cold · `20.01s` warm | **`29.53s`** cold (`12.7×`) · **`18.27s`** warm (`2.78×`) |
| **`MiniMax H3 Ref2VA`** | `int8_convrot` + `NVFP4`, `20` steps | `399.91s` cold · `1582.00s` warm | `209.29s` cold · `179.84s` warm | **`186.08s`** cold (`2.15×`) · **`160.25s`** warm (`9.87×`) |
| **`MiniMax H3 Ref2VA` (10s / 243f)** | `1344×768`, `4`-step Turbo *(with `comfy-aimdo-xpu#37` + `TORCH_CACHE_TRIM`; optional `ComfyUI-Ref2VA-VSA` for `sol-attn`)* | — *(not tested)* | — | **`490.49s`** dense · **`342.62s`** (`sol-attn`, `v0.2.7+`) *(vs `359.05s` pre-`v0.2.7`, `530.62s` pre-fix; `rel=0` VBAR)* |
| **`LTX-2.5 T2V` (22B, 5s / 121f)** | `int8_convrot` (`LTXAV` + `Gemma 4 12B`), `1280×704`, `8+3` distilled steps, `VAEDecodeTiled [512, 64, 64, 16]` | — *(not tested)* | — | **`107.99s`** cold · **`67.26s`** warm *(cached TE, `v0.2.8`; `69.04s` pre-`na3d_eager`)* |
| **`LTX-2.5 T2V` (22B, short / high-res)** | `int8_convrot`, `8+3` steps (`q=1456→5824` short · `q=8160→32640` high-res) | — *(not tested)* | — | **`26.79s`** warm (`66.66s` cold, `39.64s–47.56s` new prompt) · **`175.63s`** warm (`213.97s` cold, high-res) |
| **`Qwen Image 2.1 T2I`** | `int8_convrot`, `1024×1024`, `25` steps | — *(not tested)* | `22.48s` cold · `12.58s` warm | **`21.51s`** cold · **`11.38s`** warm |
| **`Z-Image Turbo`** | `bf16`, `1024×1024`, `8` steps | — *(not tested)* | — | **`33.41s`** cold · **`5.19s`–`5.27s`** warm |
| **`WAN 2.2 T2V 14B` (4-step LightX2V)** | `fp8_scaled` + `lightx2v` LoRA, `4` steps (`2+2`), `cfg=1.0` | — *(not tested)* | `104.37s` cold | **`93.09s`** cold · **`82.62s`** warm |
| **`WAN 2.2 T2V 14B` (Standard 20-step)** | `fp8_scaled`, `20` steps (`10+10`), `cfg=3.5` *(template default, LoRA bypassed)* | — *(not tested)* | `777.00s` | **`685.00s`–`696.00s`** |

<sub>**`cold`** = first run (loading models from disk + XPU/kernel warmup) · **`warm` (hot)** = subsequent runs with models/caches already loaded. Full tables and sample outputs in [`benchmarks/README.md`](./benchmarks/README.md).</sub>

---

## 2. Prerequisite (Required)

Your Windows ComfyUI environment **must** already have **Windows 11 x64**, **Python `3.13`**, and **`torch==2.13.0+xpu`** installed:

```powershell
"<ComfyUI_Python>\python.exe" -m pip install --upgrade torch==2.13.0+xpu torchvision==0.28.0+xpu --index-url https://download.pytorch.org/whl/xpu
```

> [!IMPORTANT]
> If Python or PyTorch does not match **`Python 3.13` + `torch==2.13.0+xpu`** (or if Intel XPU is unavailable), the extension prints a **`CONFLICT:`** message and disables itself cleanly instead of crashing ComfyUI. If an upstream ComfyUI update changes an internal hook, conflicting patches fall back to stock ComfyUI behavior.

---

## 3. Installation

Choose **one** of the options below (you do **not** need to run multiple options).

### Option A — PowerShell All-in-One Install *(Recommended)*

Clone anywhere and run `.\install.ps1`:

```powershell
git clone https://github.com/wildersa/ComfyUI-Intel-Arc-XPU.git
cd ComfyUI-Intel-Arc-XPU
.\install.ps1
```

`install.ps1` automatically searches standard ComfyUI locations (Comfy Desktop, `%USERPROFILE%\ComfyUI`, `C/D/E:\ComfyUI*`), asks only if multiple installs exist or none are found (or pass `-ComfyPath "<path>"`), copies the extension into `custom_nodes\ComfyUI-Intel-Arc-XPU`, and installs the verified `.whl` binaries into your ComfyUI `.venv`.

### Option B — ComfyUI Manager → Install via Git URL

1. Set `allow_git_url_install = True` in `<ComfyUI>\user\__manager\config.ini`.
2. In **ComfyUI Manager**, click **Install via Git URL** and paste:
   ```text
   https://github.com/wildersa/ComfyUI-Intel-Arc-XPU.git
   ```
3. Restart ComfyUI — the repository includes the bundled `.whl` files and ComfyUI Manager runs `install.py` automatically.

### Option C — ComfyUI Manager Registry *(+ PowerShell binary step)*

Per **Comfy Registry security standards**, Registry packages exclude prebuilt `.whl` binaries and automated `pip` installers. Installing **`ComfyUI Intel Arc XPU (OmniXPU Windows)`** (`comfyui-intel-arc-xpu`) via the Manager Registry installs the Python adapters and **`OmniXPU Status`** diagnostic node; finish setup by running `.\install.ps1` (Option A above) so the native `.whl` runtimes are installed into your ComfyUI environment.

- Remove any older `comfyui-xpu-backend` folder in `custom_nodes/` if present so patches do not conflict.

### Upgrading from an Earlier Version

- **Python-only updates:** Update via **ComfyUI Manager** or run `git pull` inside `custom_nodes\ComfyUI-Intel-Arc-XPU`, then restart ComfyUI.
- **Updates that include a new Windows `.whl` binary (e.g. `v0.2.10`):**
  1. Update the extension first (`git pull` inside `custom_nodes\ComfyUI-Intel-Arc-XPU`, or update via **ComfyUI Manager**).
  2. **Close ComfyUI / Comfy Desktop completely** (Windows locks native DLLs such as `aimdo_xpu.dll` while ComfyUI is running).
  3. Re-run `.\install.ps1` from the updated folder — it checks both package versions and native DLL SHA-256 hashes and reinstalls only outdated wheels (downloading from the GitHub Release if `wheels/` is not local).
     *(Alternatively, you can reinstall a specific wheel directly in your ComfyUI `.venv` using `pip install --force-reinstall --no-deps <wheel_url_or_path>`.)*

---

## 4. Required / Recommended Flags & Environment Setup

After installing, configure these two Windows settings for full performance:

### 1. ComfyUI Launch Flags *(Explicitly Recommended)*

Add these launch arguments to your ComfyUI startup command or **Comfy Desktop → Settings → Launch Arguments (`launchArgs`)**:

```text
--enable-dynamic-vram --reserve-vram 1   # secondary/compute-only Intel GPU (no monitor)
--enable-dynamic-vram --reserve-vram 2   # primary Intel GPU also driving a Windows display
```

**What works with vs. without `--enable-dynamic-vram --reserve-vram`:**
- **Without `--enable-dynamic-vram`:** Compute acceleration still works — native Intel XPU kernels (`omni_xpu_kernel`), `comfy-kitchen`'s `xpu` backend (INT8, ConvRot, FP8, W4A8), and model adapters still accelerate workflows that fit inside VRAM.
- **With `--enable-dynamic-vram --reserve-vram <1|2>`:** Unlocks **Windows `DynamicVRAM`** (`comfy-aimdo` XPU overlay), host RAM weight staging, Flash/CUTE budget calibration, and reactive PyTorch cache trimming so large `~20 GB` video models (`MiniMax H3`, `WAN 2.2`) stay resident without OOM. Avoid omitting `--reserve-vram` on Windows so WDDM always keeps safety headroom below physical capacity.

### 2. Attention Backend (`OMNI_ATTN_BACKEND`)

Windows defaults to `torch` (PyTorch SDPA) for stability. To enable CUTLASS-SYCL `CUTE` FMHA attention on Intel Arc BMG (or revert to `torch` when isolating experimental routes):

```powershell
[Environment]::SetEnvironmentVariable("OMNI_ATTN_BACKEND", "cute", "User")   # enable CUTE FMHA
[Environment]::SetEnvironmentVariable("OMNI_ATTN_BACKEND", "torch", "User")  # revert to Windows default
```

Restart ComfyUI / Comfy Desktop after changing environment variables or `launchArgs`.

---

## 5. Verify Installation

Add the **`OmniXPU Status`** node to any workflow, or check `<ComfyUI>\user\comfyui.log` in PowerShell:

```powershell
Select-String -Path "<ComfyUI>\user\comfyui.log" -Pattern "OmniXPU|comfy_kitchen backend xpu|DynamicVRAM|aimdo|Native ops|CUTE|OMNI_ATTN_BACKEND|CONFLICT|XPU out of memory"
```

**Expected when healthy:**
```text
[OmniXPU] omni_xpu_kernel 0.2.0b3+torch213.bmg - available: sdp, norm, rotary, linear_fp8, int8, layout
Found comfy_kitchen backend xpu: {'available': True, 'disabled': False, ...}
DynamicVRAM support detected and enabled
[OmniXPU] XPU RAM weight staging enabled: budget ... MiB
```

| Log Signature | Meaning / Fix |
| --- | --- |
| `[OmniXPU] CONFLICT: ... requires ... torch==2.13.0+xpu` | Incompatible Python/PyTorch build; install `torch==2.13.0+xpu` on Python `3.13`. |
| `Native Windows XPU runtime binaries (omni_xpu_kernel) are not installed` | Installed via Registry without running the extra binary setup step (`.\install.ps1` / `install.py`). |
| `XPU out of memory` *(without `DynamicVRAM support detected and enabled`)* | Add `--enable-dynamic-vram --reserve-vram 1` (or `2` with display) to your ComfyUI launch flags. |
| `experimental capability-driven BMG D128 CUTE route enabled` | `OMNI_ATTN_BACKEND=cute` hit an experimental attention route; switch `OMNI_ATTN_BACKEND` back to `torch` to isolate artifacts. |
| `Attention backend 'comfy kitchen attention' is unavailable; using PyTorch attention.` | CUDA-origin workflow; switch `ModelAttentionBackend` to `"pytorch attention"` (and bypass CUDA-only `SageAttention`/`FlashAttention` nodes). |
| `Found comfy_kitchen backend triton: {'available': False, 'disabled': True...}` | **Expected on Windows** (not an error); XPU uses the `xpu` backend, not `triton`. |

---

## 6. Workflow Compatibility (Using the XPU Kernels)

Having `torch==2.13.0+xpu`, `omni_xpu_kernel`, and `DynamicVRAM` installed is only half the setup — **your workflow also needs to hit native XPU paths** instead of emulated formats or CUDA-only custom nodes:

- **Weights (`int8_convrot` vs. `fp8_scaled`):** Prefer `int8_convrot` / `int8_tensorwise` checkpoints over NVIDIA-oriented `fp8_scaled` weights when available (FP8 often falls back to FP16 emulation on Intel Arc BMG).
- **Attention & CUDA nodes:** In workflows imported from NVIDIA setups, switch `ModelAttentionBackend` from `comfy kitchen attention` to **`pytorch attention`** and bypass CUDA-only nodes (`SageAttention`, TensorRT/Triton-only packs). Optional packs such as `ComfyUI-Ref2VA-VSA` (`BlockSparseAttention` / `sol-attn`), `InstantID`, and `ChatterBox` are automatically adapted to XPU when installed and safely skipped if absent.
- **Live diagnostics ([`ComfyUI-XPU-Advisor`](https://github.com/wildersa/ComfyUI-XPU-Advisor)):** Install our companion advisor extension to get live UI alerts whenever a workflow loads emulated FP8 weights, triggers Shared GPU Memory spills, or hits CUDA-only fallbacks.

See **[`WORKFLOW_COMPATIBILITY.md`](./WORKFLOW_COMPATIBILITY.md)** for the full workflow checklist and verification steps.

---

## 7. Licenses, Upstream Sources & Advanced Variables

- **Prefer Not to Use Prebuilt Binaries? (Build from Upstream Sources):** You can build and install each component directly from its upstream repository:
  - **`omni_xpu_kernel` & `ComfyUI-OmniXPU`:** <https://github.com/intel/llm-scaler/tree/main/omni> and <https://github.com/intel/llm-scaler/tree/main/omni/ComfyUI-OmniXPU>
  - **`comfy-kitchen-xpu-runtime`:** <https://github.com/xiangyuT/comfy-kitchen-xpu>
  - **`comfy-aimdo-xpu-runtime`:** <https://github.com/xiangyuT/comfy-aimdo-xpu>
- **Licenses:** Apache License 2.0 ([`LICENSE`](./LICENSE)) and GNU General Public License v3.0 ([`LICENSE-GPL-3.0.txt`](./LICENSE-GPL-3.0.txt) for `comfy-aimdo-xpu-runtime`).
- **Attributions & Checksums:** [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md) (`intel/llm-scaler`, `xiangyuT/comfy-kitchen-xpu`, `xiangyuT/comfy-aimdo-xpu`, `Comfy-Org/comfy-aimdo`, `oneDNN`, `Strata`, `Level Zero`, `Detours`) · [`SHA256SUMS.txt`](./SHA256SUMS.txt) · [`CHANGELOG.md`](./CHANGELOG.md).

<details>
<summary>Advanced Environment Variables &amp; Manual CLI Verification</summary>

| Variable | Default (Windows) | Purpose |
| --- | --- | --- |
| `OMNI_ATTN_BACKEND` | `torch` | `torch` (PyTorch SDPA), `cute` (CUTLASS-SYCL FMHA), `auto`, or `esimd`. |
| `OMNIXPU_PROVIDER_BOOTSTRAP` | `auto` | Provider routing mode: `auto`, `off`, or `required`. |
| `OMNIXPU_DYNAMIC_VRAM_TORCH_CACHE_TRIM` | `1` | Rate-limited `torch.xpu.empty_cache()` during `vbar_fault` pressure (`0` disables). |
| `OMNIXPU_DYNAMIC_VRAM_NON_DYNAMIC_TRIM` | `1` | Reclaims inactive DynamicVRAM VBAR before non-dynamic models such as `CausalDiffusionVAE` (`0` disables). |
| `OMNIXPU_DYNAMIC_VRAM_INTER_TILE_RECLAIM` | `1` | Inter-tile VRAM safety valve during `VAEDecodeTiled` (`0` disables). |
| `OMNIXPU_NA3D_EAGER` | `1` | Batched XPU eager `na3d` adapter for LTX-2.5 `CausalDiffusionVAE` (`0` disables; `OMNIXPU_NA3D_EAGER_GMAX` overrides group cap). |
| `OMNIXPU_XPU_MEMORY_FRACTION` | `0.99` | Caching-allocator fraction applied on prestartup (`0` / `off` disables). |
| `OMNIXPU_ENABLE` | `1` | Set to `0` to disable all OmniXPU providers and patches. |
| `OMNIXPU_DEBUG` / `OMNIXPU_DEBUG_VERBOSE` | `0` | Set to `1` for kernel or dispatch tracing. |

To inspect or rerun bundled wheel alignment from CLI (`--no-deps` + SHA-256 verified against `SHA256SUMS.txt`):

```powershell
"<ComfyUI_Python>\python.exe" install.py --dry-run
"<ComfyUI_Python>\python.exe" install.py
```

</details>
