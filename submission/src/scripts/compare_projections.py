"""So sánh phép chiếu phẳng (planar) và hình trụ (cylindrical) với cùng ảnh đầu vào và ma trận H.

python src/scripts/compare_projections.py --build
python src/scripts/compare_projections.py --sites bedroom sky --focal-ratio 0.7
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import shutil
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# Khi chạy dưới dạng subprocess (python src/scripts/compare_projections.py ...),
# Python chỉ thêm src/scripts/ vào sys.path. Cần thêm repo root để import src.scripts.*
_repo_root = str(Path(__file__).resolve().parents[2])
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from PIL import Image, ImageDraw
from scripts.final_workflow import ROOT, CORE_V0, CUDA_SOURCES, run_cmd


def build(directory):
    compiler = shutil.which('nvcc') or shutil.which('g++') or shutil.which('clang++')
    if not compiler:
        raise RuntimeError('Need nvcc, g++ or clang++ in PATH.')
    is_nvcc = Path(compiler).stem == 'nvcc'
    suffix = '.exe' if os.name == 'nt' else ''
    opt_flag = '-O3' if is_nvcc else '-O2'
    flags = [compiler, '-std=c++17', opt_flag, '-Iinclude', '-Isrc']
    binary = directory / ('stitch' + suffix)
    if is_nvcc:
        main_flags = flags + ['--fmad=false', '-Wno-deprecated-gpu-targets', '-DTRICORE_CUDA_AVAILABLE=1']
        run_cmd(main_flags + ['src/main.cu', *CORE_V0, *CUDA_SOURCES, '-o', binary])
    else:
        main_flags = flags + ['-x', 'c++', '-DTRICORE_CUDA_AVAILABLE=0']
        run_cmd(main_flags + ['src/main.cu', *CORE_V0, '-o', binary])
    test_flags = [compiler, '-std=c++17', '-O2', '-Iinclude', '-Isrc'] + ([] if is_nvcc else ['-x', 'c++'])
    for name, sources in [
        ('stage13_smoke_test', ['tests/stage13_smoke_test.cpp', 'src/v0_stage1_3.cpp']),
        ('stage45_test', ['tests/stage45_test.cpp', 'src/v0_stage4_5.cpp']),
        ('stage45_pipeline_test', ['tests/stage45_pipeline_test.cpp', *CORE_V0]),
        ('numerical_regression_test', ['tests/numerical_regression_test.cpp', *CORE_V0])]:
        test = directory / (name + suffix)
        run_cmd(test_flags + sources + ['-o', test])
        run_cmd([test])
    return binary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', action='store_true')
    parser.add_argument('--binary', type=Path)
    parser.add_argument('--sites', nargs='+', default=['bedroom', 'sky', 'classroom', 'challenge'])
    parser.add_argument('--width', type=int, default=1280)
    parser.add_argument('--focal-ratio', type=float, default=1.0,
                        help='Focal length / input width; uncalibrated trial, default 1')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'results/projections')
    args = parser.parse_args()
    import math
    if args.width <= 0 or not math.isfinite(args.focal_ratio) or args.focal_ratio <= 0:
        parser.error('width and focal-ratio must be positive and finite')
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    binary = args.binary or directory/('stitch.exe' if os.name == 'nt' else 'stitch')
    if args.build:
        binary = build(directory)
    if not binary.is_file():
        parser.error('Missing binary; use --build or --binary PATH')
    focal = args.width * args.focal_ratio
    rows, panels = [], []
    for site in args.sites:
        paths = [ROOT/f'data/benchmark/{site}_{side}_{args.width}.jpg' for side in ['left', 'right']]
        images, geometries = [], []
        for mode in ['planar', 'cylindrical']:
            stem = f'{site}_{args.width}_{mode}'
            output = directory/f'{stem}.png'
            opts = ['--focal-px', str(focal)] if mode == 'cylindrical' else []
            result = run_cmd([binary.resolve(), *paths, output, '--version', '0', '--runs', '1',
                              '--projection', mode, *opts], show=False, must_succeed=False)
            (directory/f'{stem}.log').write_text(result.stdout+result.stderr, encoding='utf-8')
            result.check_returncode()
            geometry = re.findall(r'^\[Geometry\].*$', result.stdout, re.M)
            geometries.append(geometry)
            with Image.open(output) as im:
                images.append(im.convert('RGB'))
            rows.append(dict(site=site, projection=mode, focal_px=focal if opts else None,
                             dimensions=images[-1].size, geometry=geometry,
                             input_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                             output=output.name))
        if geometries[0] != geometries[1]:
            raise RuntimeError(f'{site}: geometry changed between projections')
        # Giữ cùng tỉ lệ ở cả 2 bên: giữ nguyên tỉ lệ khung hình, không kéo giãn độc lập.
        scale = min(700/max(i.width for i in images), 400/max(i.height for i in images), 1)
        height = round(max(i.height for i in images)*scale)+55
        panel = Image.new('RGB', (1460, height), '#202630')
        draw = ImageDraw.Draw(panel)
        for col, (mode, im) in enumerate(zip(['planar', 'cylindrical'], images)):
            label = f'{site} | {mode} | {im.width} x {im.height}'
            if col: label += f' | f={focal:g}px'
            draw.text((15+col*730, 10), label, fill='white')
            thumb = im.resize((max(1, round(im.width*scale)), max(1, round(im.height*scale))), Image.Resampling.LANCZOS)
            panel.paste(thumb, (15+col*730, 40))
        panel.save(directory/f'{site}_{args.width}_comparison.png')
        panels.append(panel)
        print(f'{site}: planar {images[0].size}, cylindrical {images[1].size}; identical H/matches')
    gallery = Image.new('RGB', (1460, sum(p.height for p in panels)), '#202630')
    offset = 0
    for panel in panels:
        gallery.paste(panel, (0, offset)); offset += panel.height
    gallery.save(directory/'comparison.png')
    report = dict(method='Cùng ma trận H trong không gian ảnh; các tia đầu ra được chiếu lên hình trụ quanh camera A',
                  focal_assumption='thử nghiệm chưa hiệu chuẩn; pixel vuông, tâm ảnh A, bán cầu trước',
                  runs='1 warm-up + 1 lượt đo; thí nghiệm trực quan, không phải benchmark chính thức',
                  source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in sorted((ROOT/'src').glob('*')) if p.is_file()},
                  rows=rows)
    (directory / 'comparison.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    try:
        rel = (directory / "comparison.png").relative_to(ROOT)
        print('Gallery:', rel.as_posix())
    except Exception:
        print('Gallery:', (directory / "comparison.png").name)


if __name__ == '__main__':
    main()
