"""Đóng gói tập dữ liệu chính thức, loại trừ các file backup và kết quả cũ.

Tác giả: Nhóm 17 TriCore; hỗ trợ đóng gói dữ liệu bởi AI.
Chạy: python scripts/package_dataset.py
"""
import csv
import json
from pathlib import Path
import zipfile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def package():
    manifest = ROOT / 'data/benchmark/resize_manifest.csv'
    with manifest.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    sites = {'bedroom', 'sky', 'classroom', 'challenge'}
    expected = {(site, side, width, height)
                for site in sites for side in ('left', 'right')
                for width, height in ((1280, 720), (1920, 1080), (3840, 2160))}
    seen = set()
    paths = {ROOT/'data/README.md', ROOT/'data/benchmark/README.md', manifest}
    for row in rows:
        key = (row['site'], row['side'], int(row['width']), int(row['height']))
        if key not in expected or key in seen or row['upscaled'].lower() != 'false':
            raise ValueError(f'Invalid, duplicate or upscaled manifest row: {key}')
        seen.add(key)
        source, output = (ROOT/row['source']).resolve(), (ROOT/row['output']).resolve()
        if source.parent != (ROOT/'data/raw').resolve():
            raise ValueError(f'Source must be directly in data/raw: {source}')
        if output.parent != (ROOT/'data/benchmark').resolve():
            raise ValueError(f'Output must be directly in data/benchmark: {output}')
        with Image.open(output) as image:
            if image.format != 'JPEG' or image.mode != 'RGB' or image.size != key[2:]:
                raise ValueError(f'Invalid benchmark image: {output.name}')
            image.verify()
        paths.update((source, output))
    if seen != expected:
        raise ValueError('Dataset must contain exactly 4 pairs x 3 sizes')
    synthetic_manifest = ROOT/'data/synthetic/source_manifest.json'
    info = json.loads(synthetic_manifest.read_text(encoding='utf-8'))
    paths.update((synthetic_manifest, ROOT/'data/synthetic/source_1280.jpg',
                  ROOT/'data/raw'/Path(info['source']).name))
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    output = ROOT/'outputs/colab/Group17_Dataset.zip'
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(paths):
            archive.write(path, path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise RuntimeError('ZIP integrity check failed')
        names = archive.namelist()
        if any('/backup/' in name for name in names):
            raise RuntimeError('Backup unexpectedly included')
    print(f'{output.name}: {len(paths)} files, {output.stat().st_size/1024/1024:.1f} MiB; integrity PASS')
    return output


if __name__ == '__main__':
    package()
