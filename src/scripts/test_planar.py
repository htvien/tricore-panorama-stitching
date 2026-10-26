#!/usr/bin/env python3
"""Chuẩn bị 2 ảnh chụp bất kỳ và chạy toàn bộ pipeline V0 planar.

python src/scripts/test_planar.py left.jpg right.jpg --name courtyard --width 1280
Dùng cùng quy tắc EXIF/crop/resize như prepare_benchmark.py; ảnh gốc giữ nguyên vẹn.
"""
import argparse
import csv
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from PIL import Image, ImageOps
from src.scripts.prepare_benchmark import FIELDS, SIZES, inspect_image
from src.scripts.midterm_workflow import ROOT, CORE, TIMING


def get_binary(rebuild=False):
    directory = ROOT/'results/build/test_planar'
    binary = directory/('stitch.exe' if os.name == 'nt' else 'stitch')
    sources = [ROOT/p for p in ['src/main.cu', 'src/stb_impl.cpp', *CORE]]
    dependencies = sources + list((ROOT/'src').glob('*.h')) + list((ROOT/'src').glob('*.cuh'))
    dependencies += list((ROOT/'include').glob('*.h')) + [Path(__file__).resolve()]
    if not rebuild and binary.is_file() and all(p.stat().st_mtime_ns <= binary.stat().st_mtime_ns for p in dependencies):
        print(f'[BUILD] Using current binary: {binary}', flush=True)
        return binary
    compiler = shutil.which('nvcc') or shutil.which('g++') or shutil.which('clang++')
    if compiler is None:
        raise RuntimeError('Need nvcc, g++ or clang++ in PATH to build V0.')
    directory.mkdir(parents=True, exist_ok=True)
    lang = [] if Path(compiler).stem == 'nvcc' else ['-x', 'c++']
    command = [compiler, '-std=c++17', '-O2', '-Iinclude', '-Isrc', *lang,
               *[p.relative_to(ROOT).as_posix() for p in sources],
               '-o', binary.relative_to(ROOT).as_posix()]
    print(f'[BUILD] Compiler: {compiler}', flush=True)
    subprocess.run(command, cwd=ROOT, check=True)
    return binary


def run(args):
    sizes = SIZES if args.all_sizes else [next(s for s in SIZES if s[0] == args.width)]
    inputs = [args.left.resolve(), args.right.resolve()]
    directory = ROOT/'data/extra'/args.name
    manifest = directory/'resize_manifest.csv'
    result_dir = ROOT/'results/extra'/args.name
    timing = result_dir/'timing_v0.csv'
    records, outputs, logs = [], [], []
    # Kiểm tra tính hợp lệ của CẢ HAI ảnh và MỌI đích đến trước khi biên dịch hoặc ghi file.
    for side, source in zip(['left', 'right'], inputs):
        fmt, width, height, box = inspect_image(source)
        for w, h in sizes:
            if w > box[2]-box[0] or h > box[3]-box[1]:
                raise ValueError(f'{source}: crop {box[2]-box[0]}x{box[3]-box[1]} is too small for {w}x{h}; choose a smaller --width. No upscaling.')
            records.append(dict(source=str(source), source_format=fmt, site=args.name, side=side,
                                oriented_width=width, oriented_height=height,
                                crop_left=box[0], crop_top=box[1], crop_right=box[2], crop_bottom=box[3],
                                output=str(directory/f'{args.name}_{side}_{w}.jpg'),
                                width=w, height=h, upscaled=False))
        print(f'[INPUT] {side}: {source}; {fmt}, oriented {width}x{height}', flush=True)
    for w, _ in sizes:
        outputs.append(result_dir/f'stitched/{args.name}_v0_{w}.png')
        logs.append(result_dir/f'logs/{args.name}_{w}.log')
    destinations = [Path(r['output']) for r in records] + outputs + logs + [manifest, timing]
    if any(p.resolve() in inputs for p in destinations):
        raise ValueError('An output path equals an original input; choose another --name.')
    for p in destinations:
        if p.exists() and not args.overwrite:
            raise ValueError(f'Output exists: {p}; choose another --name or use --overwrite.')
    # Tuyệt đối không ghi đè panorama của bộ benchmark chính thức dù có cờ overwrite.
    if any((ROOT/f'data/benchmark/{args.name}_left_{w}.jpg').exists() for w, _ in SIZES):
        raise ValueError('This --name belongs to the official dataset; choose a distinct test name.')
    binary = args.binary.resolve() if args.binary else get_binary(args.rebuild)
    if not binary.is_file():
        raise FileNotFoundError(f'Binary does not exist: {binary}')
    for p in destinations:
        p.parent.mkdir(parents=True, exist_ok=True)
    for side, source in zip(['left', 'right'], inputs):
        group = [r for r in records if r['side'] == side]
        box = tuple(group[0][key] for key in ['crop_left', 'crop_top', 'crop_right', 'crop_bottom'])
        with Image.open(source) as original:
            crop = ImageOps.exif_transpose(original).convert('RGB').crop(box)
            for record in group:
                crop.resize((record['width'], record['height']), Image.Resampling.LANCZOS).save(
                    record['output'], format='JPEG', quality=95, subsampling=0)
                with Image.open(record['output']) as check:
                    if check.format != 'JPEG' or check.size != (record['width'], record['height']):
                        raise RuntimeError('Prepared JPEG verification failed')
                    check.verify()
    with manifest.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for record in records:
            row = record.copy()
            for field in ('source', 'output'):
                try:
                    row[field] = Path(row[field]).relative_to(ROOT).as_posix()
                except ValueError:
                    pass
            writer.writerow(row)
    # Chỉ xóa các file artifact cũ khi cờ --overwrite được chỉ định tường minh.
    if args.overwrite:
        for p in [*outputs, *logs, timing]:
            p.unlink(missing_ok=True)
    rows = []
    for (w, _), output, log in zip(sizes, outputs, logs):
        pair = [directory/f'{args.name}_{side}_{w}.jpg' for side in ['left', 'right']]
        command = [str(binary), *[p.relative_to(ROOT).as_posix() for p in pair],
                   output.relative_to(ROOT).as_posix(), '--version', '0',
                   '--runs', str(args.runs), '--projection', 'planar']
        print(f'[STITCH] planar {w}: 1 warm-up + {args.runs} measured runs', flush=True)
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                                encoding='utf-8', errors='replace')
        log.write_text(result.stdout+result.stderr, encoding='utf-8')
        if result.returncode:
            raise RuntimeError(f'Pipeline failed; no successful panorama for {w}. See {log}')
        lines = [s.split(',')[1:] for s in result.stdout.splitlines() if s.startswith('CSV,')]
        if len(lines) != args.runs or any(len(line) != len(TIMING) for line in lines) or not output.is_file():
            raise RuntimeError(f'Missing timing/image output; see {log}')
        rows.extend(dict(zip(TIMING, line), site=args.name, run=i) for i, line in enumerate(lines, 1))
        with Image.open(output) as panorama:
            print(f'[OUTPUT] {output} ({panorama.width}x{panorama.height})', flush=True)
        print(f'[LOG] {log}', flush=True)
    with timing.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['site', 'run', *TIMING])
        writer.writeheader(); writer.writerows(rows)
    print(f'[MANIFEST] {manifest}\n[TIMING] {timing}\n[DONE] V0 planar; original images unchanged.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('left', type=Path, help='Original reference photo A (any filename)')
    parser.add_argument('right', type=Path, help='Original photo B to warp into A frame')
    parser.add_argument('--name', default='manual_test', help='Unique test name; default manual_test')
    size = parser.add_mutually_exclusive_group()
    size.add_argument('--width', type=int, choices=[w for w, _ in SIZES], default=1280)
    size.add_argument('--all-sizes', action='store_true', help='Run all three notebook resolutions')
    parser.add_argument('--runs', type=int, default=5, help='Measured runs after one warm-up (default 5)')
    parser.add_argument('--rebuild', action='store_true', help='Force recompilation')
    parser.add_argument('--binary', type=Path, help='Reuse a binary built and verified by the notebook')
    parser.add_argument('--overwrite', action='store_true', help='Replace outputs for this test name')
    args = parser.parse_args()
    if args.binary and args.rebuild:
        parser.error('--binary and --rebuild cannot be used together')
    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]*', args.name) or args.runs < 1:
        parser.error('--name must use lowercase a-z, 0-9, _ or -; --runs must be positive')
    try:
        run(args)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f'[ERROR] {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
