"""Decode the standalone source photograph into a portable synthetic-test JPEG."""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT/'data/raw/para.jpg')
    parser.add_argument('--output', type=Path, default=ROOT/'data/synthetic/source_1280.jpg')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        parser.error('Output exists; use --overwrite deliberately.')
    try:
        import pillow_heif
    except ImportError:
        pass  # Normal JPEG sources need only Pillow.
    else:
        pillow_heif.register_heif_opener()
    from scripts.prepare_benchmark import center_crop_box
    with Image.open(args.input) as raw:
        image = ImageOps.exif_transpose(raw).convert('RGB')
        box = center_crop_box(*image.size)
        if box[2]-box[0] < 1280 or box[3]-box[1] < 720:
            parser.error('Source must support a native 1280x720 crop.')
        image = image.crop(box).resize((1280,720), Image.Resampling.LANCZOS)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        image.save(args.output, 'JPEG', quality=95, subsampling=0)
    manifest = dict(source=str(args.input.resolve()), source_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
                    output=str(args.output.resolve()), width=1280, height=720,
                    crop=list(box), jpeg_quality=95, jpeg_subsampling=0,
                    output_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest())
    args.output.with_name('source_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    import sys
    sys.path.insert(0,str(ROOT))
    main()
