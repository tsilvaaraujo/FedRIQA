"""Offline fundus preprocessing for EyeQ-style RIQA.

Mirrors EyeQ's ``EyeQ_preprocess/EyeQ_process_main.py``: for each raw fundus
image it detects the retinal field of view, crops the black border, pads to a
square, resizes (EyeQ uses 800x800) and writes a PNG. It can then filter a label
CSV down to the images that were produced, reproducing EyeQ's
``Label_EyeQ_*.filtered.csv`` (the ``.filtered`` CSVs the training code consumes
are exactly this step's output).

This stage turns the raw EyePACS ``.jpeg`` images into the processed images that
:mod:`riqa.data` reads. Run it once per split before training when the cluster
only has the raw images.

Requires OpenCV (install the ``preprocess`` extra: ``pip install riqa[preprocess]``).

Examples
--------
Process a split, then filter its label CSV::

    python -m riqa.preprocess process \\
        --raw-dir /data/eyeq/original_img/train --out-dir /data/eyeq/train \\
        --csv /data/eyeq/Label_EyeQ_train.csv \\
        --filtered-csv /data/eyeq/Label_EyeQ_train.filtered.csv

Filter a CSV on its own::

    python -m riqa.preprocess filter-csv \\
        --csv Label_EyeQ_test.csv --images-dir /data/eyeq/test \\
        --out Label_EyeQ_test.filtered.csv
"""
from __future__ import annotations

import argparse
import os
import time
from functools import partial
from glob import glob
from multiprocessing import Pool
from typing import List, Optional

import pandas as pd


def _dst_png(image_path: str, save_dir: str) -> str:
    stem = os.path.splitext(os.path.basename(image_path))[0]
    return os.path.join(save_dir, stem + ".png")


def list_images(raw_dir: str, pattern: str = "*.jpeg", recursive: bool = False) -> List[str]:
    """Sorted paths matching ``pattern`` under ``raw_dir`` (any depth if ``recursive``)."""
    if recursive:
        return sorted(glob(os.path.join(raw_dir, "**", pattern), recursive=True))
    return sorted(glob(os.path.join(raw_dir, pattern)))


def process_image(image_path: str, save_dir: str, size: int = 800):
    """Preprocess one raw fundus image into ``save_dir`` as a PNG.

    Returns ``(status, failure, elapsed)`` where ``status`` is 1 on success,
    0 if skipped (already present) or failed; ``failure`` is non-empty only on
    an actual failure. Mirrors EyeQ's worker semantics.
    """
    # imported here so CSV filtering never needs OpenCV
    import cv2

    from . import fundus_prep as prep

    dst = _dst_png(image_path, save_dir)
    if os.path.exists(dst):
        return 0, "", 0.0
    try:
        t0 = time.time()
        img = prep.imread(image_path)
        r_img, _borders, _mask = prep.process_without_gb(img)
        r_img = cv2.resize(r_img, (size, size))
        prep.imwrite(dst, r_img)
        return 1, "", time.time() - t0
    except Exception as e:
        return 0, f"{image_path} | {type(e).__name__}: {e}", 0.0


def process_split(
    raw_dir: str,
    out_dir: str,
    pattern: str = "*.jpeg",
    size: int = 800,
    workers: Optional[int] = None,
    recursive: bool = False,
) -> dict:
    """Preprocess every image matching ``pattern`` in ``raw_dir`` into ``out_dir``.

    ``workers`` of 0 or 1 runs serially (handy for tests); otherwise a process
    pool is used. ``recursive`` matches ``pattern`` at any depth and flattens the
    output to ``{stem}.png`` (image stems must be unique across subdirectories).
    Returns a stats dict (found/success/failures/times).
    """
    os.makedirs(out_dir, exist_ok=True)
    image_list: List[str] = list_images(raw_dir, pattern, recursive)
    worker = partial(process_image, save_dir=out_dir, size=size)

    success = 0
    failures: List[str] = []
    times: List[float] = []

    def _consume(results):
        nonlocal success
        for status, failure, elapsed in results:
            if status:
                success += 1
                times.append(elapsed)
            elif failure:
                failures.append(failure)

    if workers in (0, 1):
        _consume(worker(p) for p in image_list)
    else:
        with Pool(workers) as pool:
            _consume(pool.imap_unordered(worker, image_list, chunksize=64))

    return {
        "found": len(image_list),
        "success": success,
        "failures": failures,
        "times": times,
    }


def _image_to_png_name(image_name: str) -> str:
    base, _ = os.path.splitext(image_name)
    return base + ".png"


def filter_csv(csv_path: str, images_dir: str, out_path: str) -> dict:
    """Write ``out_path`` keeping only rows whose processed PNG exists.

    Reproduces EyeQ's ``Label_EyeQ_*.filtered.csv``.
    """
    df = pd.read_csv(csv_path)
    if "image" not in df.columns:
        raise ValueError("CSV missing required 'image' column")

    kept_rows = []
    missing = []
    for _, row in df.iterrows():
        png_name = _image_to_png_name(str(row["image"]))
        if os.path.exists(os.path.join(images_dir, png_name)):
            kept_rows.append(row)
        else:
            missing.append(png_name)

    out_df = pd.DataFrame(kept_rows, columns=df.columns)
    out_df.to_csv(out_path, index=False)
    return {"input": len(df), "kept": len(out_df), "missing": len(missing)}


def _cmd_process(args: argparse.Namespace) -> int:
    t0 = time.time()
    stats = process_split(
        args.raw_dir, args.out_dir, pattern=args.pattern, size=args.size,
        workers=args.workers, recursive=args.recursive,
    )
    elapsed = time.time() - t0
    avg = sum(stats["times"]) / len(stats["times"]) if stats["times"] else 0.0
    print(f"[process] found={stats['found']} success={stats['success']} "
          f"failures={len(stats['failures'])} total={elapsed:.1f}s avg={avg:.3f}s")
    if stats["failures"]:
        print(f"[process] first failure: {stats['failures'][0]}")

    if args.csv and args.filtered_csv:
        fstats = filter_csv(args.csv, args.out_dir, args.filtered_csv)
        print(f"[filter] input={fstats['input']} kept={fstats['kept']} "
              f"missing={fstats['missing']} -> {args.filtered_csv}")
    return 0


def _cmd_filter_csv(args: argparse.Namespace) -> int:
    fstats = filter_csv(args.csv, args.images_dir, args.out)
    print(f"[filter] input={fstats['input']} kept={fstats['kept']} "
          f"missing={fstats['missing']} -> {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="riqa.preprocess",
        description="EyeQ-style fundus preprocessing (FOV crop + resize) and CSV filtering.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("process", help="Crop + resize raw images for one split.")
    p.add_argument("--raw-dir", required=True, help="Directory with raw fundus images.")
    p.add_argument("--out-dir", required=True, help="Output directory for processed PNGs.")
    p.add_argument("--pattern", default="*.jpeg", help="Glob for raw images (default: *.jpeg).")
    p.add_argument("--recursive", action="store_true",
                   help="Match the pattern at any depth, flattening output to {stem}.png.")
    p.add_argument("--size", type=int, default=800, help="Output square size (default: 800).")
    p.add_argument("--workers", type=int, default=None,
                   help="Process pool size; 0 or 1 runs serially (default: all CPUs).")
    p.add_argument("--csv", default=None, help="Optional label CSV to filter after processing.")
    p.add_argument("--filtered-csv", default=None,
                   help="Output path for the filtered CSV (used with --csv).")
    p.set_defaults(func=_cmd_process)

    f = sub.add_parser("filter-csv", help="Keep only CSV rows whose processed image exists.")
    f.add_argument("--csv", required=True, help="Input label CSV.")
    f.add_argument("--images-dir", required=True, help="Directory with processed PNGs.")
    f.add_argument("--out", required=True, help="Output filtered CSV.")
    f.set_defaults(func=_cmd_filter_csv)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
