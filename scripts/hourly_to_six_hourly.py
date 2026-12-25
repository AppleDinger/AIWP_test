r"""One-off utility to subsample existing hourly ERA5 GRIB files to 6-hourly (00/06/12/18 UTC).

Reduces already-downloaded hourly pressure-level and single-level GRIB files by ~6x
without re-downloading from CDS or re-encoding GRIB data.

Examples (Windows cmd):
  python scripts\hourly_to_six_hourly.py path\to\era5_single_2017_01.grib path\to\era5_single_2017_02.grib path\to\era5_pressure_2017_01.grib
  python scripts\hourly_to_six_hourly.py --in-place path\to\era5_pressure_2017_01.grib
  python scripts\hourly_to_six_hourly.py --dir datasets --in-place
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

import eccodes

SIX_HOURLY_TIMES = {0, 600, 1200, 1800}


def _stream_filter(src: Path, dst: Path, keep_tp_hourly: bool = False) -> tuple[int, int]:
    """Stream GRIB messages from `src` to `dst`, keeping 00/06/12/18 UTC."""
    total = 0
    kept = 0
    with src.open("rb") as fin, dst.open("wb") as fout:
        while (gid := eccodes.codes_grib_new_from_file(fin)) is not None:
            try:
                total += 1
                vtime = int(eccodes.codes_get(gid, "validityTime"))
                keep = vtime in SIX_HOURLY_TIMES
                if not keep and keep_tp_hourly and str(eccodes.codes_get(gid, "shortName")) == "tp":
                    keep = True
                if keep:
                    eccodes.codes_write(gid, fout)
                    kept += 1
            finally:
                eccodes.codes_release(gid)
    return total, kept


def filter_grib_6hourly(
    src: Path,
    dst: Path | None = None,
    in_place: bool = False,
    keep_tp_hourly: bool = False,
) -> tuple[int, int, int, int]:
    """Filter GRIB messages in `src` to 00/06/12/18 UTC.

    Returns (total_msgs, kept_msgs, orig_bytes, new_bytes).
    """
    if not src.exists() or src.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty GRIB file: {src}")

    if in_place and dst is not None:
        raise ValueError("Cannot pass both dst and in_place=True.")

    target = src if in_place else (dst or src.with_name(f"{src.stem}_6h{src.suffix}"))
    part = target.with_name(f"{target.name}.part")
    target.parent.mkdir(parents=True, exist_ok=True)
    orig_bytes = src.stat().st_size

    try:
        if in_place:
            # Run filtering in a child process so libeccodes.dll releases `src` on Windows before replace().
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--_worker",
                str(src),
                "--_worker-dst",
                str(part),
            ]
            if keep_tp_hourly:
                cmd.append("--keep-tp-hourly")
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            total_s, kept_s = res.stdout.strip().splitlines()[-1].split(",")
            total, kept = int(total_s), int(kept_s)
        else:
            total, kept = _stream_filter(src, part, keep_tp_hourly=keep_tp_hourly)
    except Exception:
        part.unlink(missing_ok=True)
        raise

    if kept == 0:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"No 6-hourly messages found in {src} (total={total}).")

    if in_place and kept == total:
        part.unlink(missing_ok=True)
        print(f"[skip] {src.name} is already 6-hourly ({kept} msgs)")
        return total, kept, orig_bytes, orig_bytes

    part.replace(target)
    new_bytes = target.stat().st_size
    pct = (1.0 - new_bytes / orig_bytes) * 100.0 if orig_bytes else 0.0
    print(
        f"[done] {src.name} -> {target.name} | "
        f"msgs: {total} -> {kept} | "
        f"size: {orig_bytes / (1024 ** 2):.1f} MB -> {new_bytes / (1024 ** 2):.1f} MB ({pct:.1f}% smaller)"
    )
    return total, kept, orig_bytes, new_bytes


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Subsample hourly ERA5 GRIB files to 6-hourly (00:00, 06:00, 12:00, 18:00 UTC)."
    )
    parser.add_argument("files", nargs="*", type=Path, help="GRIB file(s) to subsample")
    parser.add_argument("--dir", type=Path, default=None, help="Recursively process all *.grib files under this directory")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional output directory (keeps original filenames)")
    parser.add_argument("--in-place", action="store_true", help="Atomically replace each original GRIB after filtering")
    parser.add_argument(
        "--keep-tp-hourly",
        action="store_true",
        help="Keep all 24h for total_precipitation (tp) in single-level GRIBs for exact 6h accumulation",
    )
    parser.add_argument("--_worker", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-dst", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._worker is not None:
        total, kept = _stream_filter(args._worker, args._worker_dst, keep_tp_hourly=args.keep_tp_hourly)
        print(f"{total},{kept}")
        return 0

    inputs: list[Path] = list(args.files)
    if args.dir is not None:
        inputs.extend(sorted(args.dir.rglob("*.grib")))

    unique_inputs: list[Path] = []
    seen: set[Path] = set()
    for p in inputs:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique_inputs.append(p)

    if not unique_inputs:
        parser.error("Provide one or more .grib file paths or --dir <folder>.")

    if args.in_place and args.out_dir is not None:
        parser.error("Cannot use --in-place together with --out-dir.")

    for src in unique_inputs:
        dst = (args.out_dir / src.name) if args.out_dir is not None else None
        filter_grib_6hourly(
            src=src,
            dst=dst,
            in_place=args.in_place,
            keep_tp_hourly=args.keep_tp_hourly,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
