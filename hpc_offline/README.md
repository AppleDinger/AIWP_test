# Air-Gapped HPC Offline Packager (`hpc_offline/`)

Use this directory on an **internet-connected Windows 11 (or Linux) PC** to download everything needed for an **air-gapped Linux HPC** without installing Linux/CUDA wheels into your local Windows `.venv`:

- `python_portable.tar.gz` — Standalone Linux CPython 3.11 (`_ctypes`, `libffi`, `ssl`, `pip`)
- `wheelhouse/*.whl` — All Linux `manylinux` wheels + VCS wheels (`graphcast`, `xarray_jax`)
- `outputs/gc_cache/` — GraphCast checkpoints, normalization stats, sample template
- `outputs/fcn_cache/` & `outputs/pangu_cache/` — FourCastNet SFNO + Pangu 24h/6h ONNX models (via `--prefetch-e2s` isolated `.hpc_prefetch_venv`)

---

## Step 1 — Probe Your HPC Node First (Once)
On the HPC, run the read-only probe to confirm `cuda12` vs `cuda13`:
```bash
bash linux_hpc/hpc_probe.sh
```

## Step 2 — Build the Full Offline Bundle on Windows (Internet PC)
```powershell
# Interactive guided prompts (asks cuda12 vs cuda13, profile, and isolated Earth2Studio prefetch):
.\hpc_offline\build_hpc_bundle.ps1

# Or non-interactive one-liner (after confirming cuda12 on your HPC):
.\hpc_offline\build_hpc_bundle.ps1 -Cuda cuda12 -PythonVersion 3.11 -Profile all -PrefetchE2S -NonInteractive
```

Verify the bundle before transferring to the HPC:
```powershell
python hpc_offline/verify_offline_bundle.py
```

## Step 3 — Install on Air-Gapped HPC (Zero Internet Required)
After copying the repo (`wheelhouse/`, `python_portable.tar.gz`, `outputs/`, and `datasets/`) to the HPC:
```bash
bash hpc_offline/install_on_hpc.sh
source .venv/bin/activate
```
