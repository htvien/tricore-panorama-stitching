#!/usr/bin/env python3
"""Prepare paired 16:9 benchmark JPEGs from raw photographs.

Install: python -m pip install Pillow pillow-heif
Run:     python scripts/prepare_benchmark.py

HEIC data is detected by Pillow's HEIF plugin even if its suffix is .jpg.
The default refuses upscaling and overwriting existing benchmark files.
"""

import argparse
import csv
from pathlib import Path
import re
import sys

from PIL import Image, ImageOps, UnidentifiedImageError

try:
    import pillow_heif
except ImportError:
    pillow_heif = None
else:
    pillow_heif.register_heif_opener()


SIZES = ((1280, 720), (1920, 1080), (3840, 2160))
NAME = re.compile(r"(?P<site>.+)_(?P<side>left|right)(?:_original)?$", re.IGNORECASE)
EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".tif", ".tiff", ".webp"}
FIELDS = ("source", "source_format", "site", "side", "oriented_width", "oriented_height",
          "crop_left", "crop_top", "crop_right", "crop_bottom", "output",
          "width", "height", "upscaled")


def center_crop_box(width, height):
    """Largest centered crop with exact integer 16:9 dimensions."""
    unit = min(width // 16, height // 9)
    if unit < 1:
        raise ValueError("Image is too small for a 16:9 crop")
    crop_width, crop_height = unit * 16, unit * 9
    left, top = (width - crop_width) // 2, (height - crop_height) // 2
    return left, top, left + crop_width, top + crop_height


def discover(input_dir, exclude=("para.jpg",)):
    pairs = {}
    for path in sorted(input_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        if path.name in exclude:
            print(f"[SKIP] {path.name}: excluded standalone synthetic source")
            continue
        match = NAME.fullmatch(path.stem)
        if match is None:
            raise ValueError(f"Unrecognized raw filename: {path.name}; expected <site>_left/right[_original]")
        site, side = match.group("site").lower(), match.group("side").lower()
        pair = pairs.setdefault(site, {})
        if side in pair:
            raise ValueError(f"Duplicate {site}/{side}: {pair[side].name} and {path.name}")
        pair[side] = path
    if not pairs:
        raise ValueError(f"No supported photographs in {input_dir}")
    for site, pair in pairs.items():
        if set(pair) != {"left", "right"}:
            raise ValueError(f"Incomplete pair: {site}; both left and right are required")
    return [(site, side, pairs[site][side]) for site in sorted(pairs) for side in ("left", "right")]


def inspect_image(path):
    try:
        with Image.open(path) as original:
            source_format = original.format
            oriented = ImageOps.exif_transpose(original)
            oriented.load()  # Decode during preflight, before creating any output.
            width, height = oriented.size
            return source_format, width, height, center_crop_box(width, height)
    except UnidentifiedImageError as exc:
        hint = " Install HEIC support: python -m pip install pillow-heif" if pillow_heif is None else ""
        raise ValueError(f"Cannot decode {path.name}.{hint}") from exc


def prepare(args):
    input_dir, output_dir = args.input.resolve(), args.output.resolve()
    if not input_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {input_dir}")
    if output_dir == input_dir or input_dir in output_dir.parents or output_dir in input_dir.parents:
        raise ValueError("Input and output directories must be separate, not nested")
    records = []
    manifest = output_dir / "resize_manifest.csv"
    # Preflight the full dataset: missing decoder, undersized source or name
    # collision must fail before replacing/generating benchmark files.
    for site, side, path in discover(input_dir, getattr(args, "exclude", ["para.jpg"])):
        fmt, width, height, box = inspect_image(path)
        crop_width, crop_height = box[2] - box[0], box[3] - box[1]
        for target_width, target_height in SIZES:
            upscaled = target_width > crop_width or target_height > crop_height
            if upscaled and not args.allow_upscale:
                raise ValueError(f"{path.name}: oriented {width}x{height}, crop {crop_width}x{crop_height}; "
                                 f"cannot produce native {target_width}x{target_height}. "
                                 "Use a larger original; --allow-upscale is for explicitly labeled experiments only.")
            destination = output_dir / f"{site}_{side}_{target_width}.jpg"
            if destination.exists() and not args.overwrite:
                raise ValueError(f"Output already exists: {destination}; use --overwrite deliberately")
            records.append(dict(source=str(path), source_format=fmt, site=site, side=side,
                                oriented_width=width, oriented_height=height,
                                crop_left=box[0], crop_top=box[1], crop_right=box[2], crop_bottom=box[3],
                                output=str(destination), width=target_width, height=target_height,
                                upscaled=upscaled))
        print(f"[CHECK] {path.name}: {fmt}, oriented {width}x{height}, crop {crop_width}x{crop_height}")
    if manifest.exists() and not args.overwrite:
        raise ValueError(f"Manifest already exists: {manifest}; use --overwrite deliberately")
    if args.dry_run:
        print(f"[DRY RUN] {len(records)} JPEGs from {len(records) // 6} pairs; no files written")
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    # Resize every size directly from the same cropped original (no cascaded resize).
    for start in range(0, len(records), len(SIZES)):
        group = records[start:start + len(SIZES)]
        first = group[0]
        with Image.open(first["source"]) as original:
            rgb = ImageOps.exif_transpose(original).convert("RGB")
            crop = rgb.crop((first["crop_left"], first["crop_top"], first["crop_right"], first["crop_bottom"]))
            for record in group:
                destination = Path(record["output"])
                resized = crop.resize((record["width"], record["height"]), Image.Resampling.LANCZOS)
                # Do not copy EXIF orientation: pixels have already been transposed.
                resized.save(destination, format="JPEG", quality=args.quality, subsampling=0)
                with Image.open(destination) as check:
                    if check.format != "JPEG" or check.size != (record["width"], record["height"]):
                        raise RuntimeError(f"Output verification failed: {destination}")
                    check.verify()
                print(f"[WRITE] {destination.name}: {record['width']}x{record['height']}"
                      + (" [UPSCALED]" if record["upscaled"] else ""))
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    print(f"[DONE] {len(records)} JPEGs; manifest: {manifest}")


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=root / "data/raw")
    parser.add_argument("--output", type=Path, default=root / "data/benchmark")
    parser.add_argument("--exclude", action="append", default=["para.jpg"],
                        help="Raw filenames to skip; para.jpg is reserved for synthetic evaluation")
    parser.add_argument("--quality", type=int, default=95)
    parser.add_argument("--overwrite", action="store_true", help="Replace matching output names and manifest only")
    parser.add_argument("--allow-upscale", action="store_true", help="Allow enlargement and label it in the manifest")
    parser.add_argument("--dry-run", action="store_true", help="Validate and list the plan without writing files")
    args = parser.parse_args()
    if not 1 <= args.quality <= 100:
        parser.error("--quality must be in [1, 100]")
    try:
        prepare(args)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
