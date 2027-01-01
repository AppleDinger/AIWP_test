# Unified Model Runner Guide (`colab/run_model.py`)

`colab/run_model.py` is the **single entrypoint** for executing or importing individual global model runs (`graphcast` / `gc_topmodel`, `fourcastnet`, or `pangu`) on Google Colab (or Linux/CPU). It runs **one model per invocation** and writes standardized metrics, NetCDF (and optional Zarr) forecasts, manifests, and individual plots to `<out_dir>/<model>/<run_id>/`.

---

## 1. Interactive Prompts vs. Colab Subprocess Execution

In Google Colab notebooks (`colab/AIWP_Colab_Runner.ipynb`), prefer passing `--non-interactive` so each model runs cleanly in its own subprocess and releases GPU VRAM before the next model starts:

```bash
python colab/run_model.py
```

Interactive prompts in order:
1. **Model selection:** `graphcast` (also accepts `--model gc_topmodel` CLI alias), `fourcastnet`, or `pangu`.
2. **Variant / checkpoint:**
   - `graphcast`: `operational` (`0.25°`, 13L — default), `graphcast` (`0.25°`, 37L), `small` (`1.0°`, 13L — Colab T4/CPU friendly).
   - `fourcastnet`: `fcnv2_sm` (SFNO 73ch, `0.25°`), `fcn` (AFNO 26ch, `0.25°`).
   - `pangu`: `pangu24_6` (24h+6h cascade), `pangu24`, `pangu6` — plus optional prompt to import pre-computed Pangu NetCDF files instead of running ONNX.
3. **Date range (`ddmmyy-ddmmyy`):** e.g. `010124-210124`.
4. **Initialization UTC cycle (`--init-hour`):** `00` (default), `06`, `12`, `18`, or `all` (all 4 cycles/day).
5. **Lead horizon (`--days`):** default `10` days (`40` steps of `6h`).
6. **Stride (`--stride-days`):** days between init timestamps (default = `--days`).
7. **Hyperparameters:** `--batch-size` (default `1`), `--precision` (`bf16`/`fp16`/`fp32`), `--device` (`auto`/`cpu`/`cuda:0`), `--seed` (default `0`).
8. **Pre-run summary & confirmation** before starting inference.

---

## 2. Non-Interactive CLI Flags (`--non-interactive`)

With `--non-interactive`, missing `--model` or `--range` raises an error immediately instead of blocking on `input()`; all optional hyperparameters use their defaults.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--model` | *(required)* | `graphcast`, `gc_topmodel`, `fourcastnet`, or `pangu` |
| `--variant` | model default | `operational`/`graphcast`/`small`, `fcnv2_sm`/`fcn`, `pangu24_6`/`pangu24`/`pangu6` |
| `--range` | *(required)* | `ddmmyy-ddmmyy` global evaluation window |
| `--init-hour` | `00` | `00`, `06`, `12`, `18`, or `all` |
| `--days` | `10` | Forecast lead horizon in days |
| `--stride-days` | `--days` | Days between consecutive init dates |
| `--batch-size` | `1` | Parallel forecast windows (GraphCast; keep `1` on Colab T4 16 GB) |
| `--precision` | `bf16` / `fp16` / `fp32` | `bf16` (GraphCast), `fp16` (FourCastNet), `fp32` (Pangu) |
| `--device` | `auto` | `auto` (uses GPU if available, otherwise falls back to CPU), `cpu`, or `cuda:0` |
| `--seed` | `0` | Deterministic RNG seed |
| `--num-shards` / `--shard-id` | `1` / `0` | Optional init-time sharding |
| `--auto-multi-gpu` | `false` | Fan out GraphCast across all detected GPUs and merge |
| `--zarr` | `false` | Also write `forecast.zarr` alongside `forecast.nc` |
| `--import-path` | `None` | Import external Pangu `.nc` file/folder (`--model pangu`) |
| `--check-only` | `false` | Validate env checks, weights, and ERA5 GRIBs and exit |
| `--skip-plots` | `false` | Skip generating `plots/` inside the model run folder |
| `--datasets-dir` | `datasets` / `datasets_2026` | Raw ERA5 GRIB directory (e.g. `/content/AIWP_data/datasets`) |
| `--cache-root` | `outputs` | Cache root (`gc_cache/`, `fcn_cache/`, `pangu_cache/`) |
| `--out-dir` | `outputs` | Output root |

### CPU Fallback Behavior (All 3 Models)
When `--device auto` finds no GPU (e.g., a Colab CPU runtime)—or when `--device cpu` is passed explicitly—every model falls back to CPU execution:
- **GraphCast (`gc_topmodel`):** Sets `JAX_PLATFORMS=cpu` before importing JAX (use `--precision fp32` for faster CPU math; best paired with `--variant small` on Colab Free RAM).
- **FourCastNet:** Falls back to `torch.device("cpu")` and automatically disables `fp16` half-precision casting.
- **Pangu-Weather:** Uses ONNX Runtime `CPUExecutionProvider` with memory-arena guards enabled.
