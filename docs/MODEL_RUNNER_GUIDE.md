# Unified Model Runner Guide (`scripts/run_model.py`)

`scripts/run_model.py` is the **single entrypoint** for executing or importing individual model runs (`graphcast`, `fourcastnet`, or `pangu`). It runs **one model per invocation** and writes standardized metrics, NetCDF forecasts, manifests, and individual plots to `outputs/<model>/<run_id>/`.

---

## 1. Interactive Terminal Prompts

Run without flags to use guided terminal prompts (defaults shown in `[brackets]`):

```bash
python scripts/run_model.py
```

Prompts in order:
1. **Model selection:** `graphcast`, `fourcastnet`, or `pangu`.
2. **Variant / checkpoint:**
   - `graphcast`: `operational` (`0.25°`, 13L), `graphcast` (`0.25°`, 37L), `small` (`1.0°`, 13L).
   - `fourcastnet`: `fcnv2_sm` (SFNO 73ch, `0.25°`), `fcn` (AFNO 26ch, `0.25°`).
   - `pangu`: `pangu24_6` (24h+6h cascade), `pangu24`, `pangu6` — plus optional prompt to import pre-computed Pangu NetCDF files instead of running ONNX.
3. **Date range (`ddmmyy-ddmmyy`):** e.g. `010124-310124`.
4. **Initialization UTC cycle (`--init-hour`):** `00` (default), `06`, `12`, `18`, or `all` (all 4 cycles/day).
5. **Lead horizon (`--days`):** default `10` days (`40` steps of `6h`).
6. **Stride (`--stride-days`):** days between init timestamps (default = `--days`).
7. **Hyperparameters:** `--batch-size` (default `1`), `--precision` (`bf16`/`fp16`/`fp32`), `--device` (`auto`/`cpu`/`cuda:0`), `--seed` (default `0`), plus multi-GPU prompt if >1 NVIDIA GPU is detected.
8. **Pre-run summary & confirmation** before starting inference.

---

## 2. Non-Interactive CLI Flags (`--non-interactive`)

With `--non-interactive`, missing `--model` or `--range` raises an error immediately instead of blocking on `input()`; all optional hyperparameters use their defaults.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--model` | *(required)* | `graphcast`, `fourcastnet`, or `pangu` |
| `--variant` | model default | `operational`/`graphcast`/`small`, `fcnv2_sm`/`fcn`, `pangu24_6`/`pangu24`/`pangu6` |
| `--range` | *(required)* | `ddmmyy-ddmmyy` window |
| `--init-hour` | `00` | `00`, `06`, `12`, `18`, or `all` |
| `--days` | `10` | Forecast lead horizon in days |
| `--stride-days` | `--days` | Days between consecutive init dates |
| `--batch-size` | `1` | Parallel forecast windows (GraphCast) |
| `--precision` | `bf16` / `fp16` / `fp32` | `bf16` (GraphCast), `fp16` (FourCastNet), `fp32` (Pangu) |
| `--device` | `auto` | `auto`, `cpu`, or `cuda:0` |
| `--seed` | `0` | Deterministic RNG seed |
| `--num-shards` / `--shard-id` | `1` / `0` | Slurm array sharding |
| `--auto-multi-gpu` | `false` | Fan out GraphCast across all detected GPUs and merge |
| `--import-path` | `None` | Import external Pangu `.nc` file/folder (`--model pangu`) |
| `--check-only` | `false` | Validate required weights + ERA5 GRIBs and exit |
| `--skip-plots` | `false` | Skip generating `plots/` inside the model run folder |
| `--datasets-dir` | `datasets` / `datasets_2026` | Raw ERA5 GRIB directory |
| `--cache-root` | `outputs` | Cache root (`gc_cache/`, `fcn_cache/`, `pangu_cache/`) |
| `--out-dir` | `outputs` | Output root |
