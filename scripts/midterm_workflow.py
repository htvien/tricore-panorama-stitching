"""Shared CPU build/validation/benchmark workflow used by the midterm notebook.
Authors: TriCore; AI-assisted integration. C++ source remains in src/.
"""
from pathlib import Path
import csv
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TIMING = ['version', 'width', 'height', 'stage1_ms', 'stage2_ms', 'stage3_ms',
          'stage4_ms', 'stage5_ms', 'stage6_ms', 'transfer_ms', 'total_ms']
CORE = ['src/v0_sequential.cpp', 'src/v0_stage1_3.cpp', 'src/v0_stage4_5.cpp',
        'src/v0_stage6.cpp', 'src/eval_homography.cpp']


def command(args, show=True, must_succeed=True):
    result = subprocess.run([str(x) for x in args], cwd=ROOT, capture_output=True,
                            text=True, encoding='utf-8', errors='replace')
    if show or result.returncode:
        print(result.stdout, end=''); print(result.stderr, end='')
    if must_succeed:
        result.check_returncode()
    return result


def build():
    compiler = shutil.which('nvcc') or shutil.which('g++') or shutil.which('clang++')
    if compiler is None:
        raise RuntimeError('Need nvcc or g++/clang++ in PATH; install before running.')
    cuda_compiler = Path(compiler).stem == 'nvcc'
    out = ROOT / 'results/build'
    out.mkdir(parents=True, exist_ok=True)
    suffix = '.exe' if os.name == 'nt' else ''
    flags = [compiler, '-std=c++17', '-O2', '-Iinclude', '-Isrc']
    binary = out / ('stitch' + suffix)
    language = [] if cuda_compiler else ['-x', 'c++']
    command(flags + language + ['src/main.cu', 'src/stb_impl.cpp', *CORE, '-o', binary])
    # Tests are C++ CPU programs; the same compiler and flags are used for consistency.
    for name, sources in [
        ('stage13_smoke_test', ['tests/stage13_smoke_test.cpp', 'src/v0_stage1_3.cpp']),
        ('stage45_test', ['tests/stage45_test.cpp', 'src/v0_stage4_5.cpp']),
        ('stage45_pipeline_test', ['tests/stage45_pipeline_test.cpp', *CORE])]:
        test = out / (name + suffix)
        command(flags + sources + ['-o', test])
        command([test])
    code_hash = hashlib.sha256()
    for path in sorted((ROOT / 'src').glob('*')):
        if path.is_file():
            code_hash.update(path.name.encode()); code_hash.update(path.read_bytes())
    gpu = 'not available; V0 uses CPU'
    if shutil.which('nvidia-smi'):
        gpu = command(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                      show=False, must_succeed=False).stdout.strip() or gpu
    env = dict(platform=platform.platform(), cpu=platform.processor() or 'unknown',
               python=sys.version.split()[0], compiler=command([compiler, '--version'], show=False).stdout.strip(),
               gpu=gpu, execution='V0 CPU single-threaded; GPU not used',
               source_sha256=code_hash.hexdigest(), runs=5, warmup=1)
    (ROOT/'results/environment.json').write_text(json.dumps(env, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(env, ensure_ascii=False, indent=2))
    return binary


def dataset():
    from PIL import Image
    sites = sorted({p.name.rsplit('_left_', 1)[0] for p in (ROOT/'data/benchmark').glob('*_left_*.jpg')})
    if len([s for s in sites if s != 'challenge']) < 3 or 'challenge' not in sites:
        raise RuntimeError('Need 3 standard pairs and one named challenge pair in data/benchmark.')
    pairs = []
    for site in sites:
        for width, height in [(1280,720), (1920,1080), (3840,2160)]:
            a = ROOT/f'data/benchmark/{site}_left_{width}.jpg'
            b = ROOT/f'data/benchmark/{site}_right_{width}.jpg'
            for path in [a,b]:
                with Image.open(path) as image:
                    if image.size != (width,height) or image.format != 'JPEG':
                        raise ValueError(f'Invalid benchmark dimensions/format: {path}')
                    image.verify()
            pairs.append((site,width,height,a,b))
    print(f'Dataset PASS: {len(sites)} pairs, {len(pairs)} configurations, three resolutions.')
    return pairs


def synthetic(binary):
    rows = []
    source = ROOT/'data/synthetic/source_1280.jpg'
    if not source.is_file():
        raise FileNotFoundError('Missing synthetic source JPEG. See docs/testing-stage45.md.')
    for case in ['translation','projective']:
        directory = ROOT/f'results/synthetic/{case}'
        result = command([binary,'--eval-synthetic',source,f'tests/data/H_{case}.txt',
                          '--max-error-px','1','--save-synthetic',directory])
        line = next((s for s in result.stdout.splitlines() if s.startswith('EVAL,')),None)
        if line is None: raise RuntimeError('Missing evaluation metrics')
        values = line.split(',')[1:]
        rows.append(dict(case=case,matches=int(values[0]),inliers=int(values[1]),
                         mean_corner_px=float(values[2]),max_corner_px=float(values[3]),mean_grid_px=float(values[4])))
    reject = command([binary,'--eval-synthetic',source,'tests/data/H_projective.txt',
                      '--max-error-px','0.000000001'],show=False,must_succeed=False)
    if reject.returncode == 0 or 'Synthetic FAIL' not in reject.stdout:
        raise RuntimeError('Negative accuracy-threshold test failed')
    print('PASS: excessive reprojection error returns failure.')
    (ROOT/'results/correctness.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    return rows


def benchmark(binary, runs=5):
    if runs < 5: raise ValueError('Official benchmark requires at least five measured runs.')
    pairs = dataset()
    rows, geometry, failures = [], [], []
    logs = ROOT/'results/logs'; logs.mkdir(parents=True,exist_ok=True)
    (ROOT/'results/stitched').mkdir(parents=True,exist_ok=True)
    for site,width,height,a,b in pairs:
        output = ROOT/f'results/stitched/{site}_v0_{width}.png'
        result = command([binary,a,b,output,'--version','0','--runs',str(runs)],show=False,must_succeed=False)
        (logs/f'{site}_{width}.log').write_text(result.stdout+result.stderr,encoding='utf-8')
        if result.returncode:
            failures.append(dict(site=site,width=width,reason='pipeline exit '+str(result.returncode)))
            continue
        lines = [s for s in result.stdout.splitlines() if s.startswith('CSV,')]
        if len(lines) != runs: raise RuntimeError(f'Expected {runs} timing rows for {site}/{width}')
        for run,line in enumerate(lines,1):
            values = line.split(',')[1:]
            if len(values) != len(TIMING): raise ValueError('Unexpected CSV schema')
            row = dict(zip(TIMING,values)); row.update(site=site,run=run)
            for field in TIMING[3:]:
                import math
                if not math.isfinite(float(row[field])) or float(row[field]) < 0: raise ValueError('Invalid timing')
            rows.append(row)
        match = re.search(r'keypoints=(\d+)/(\d+) matches=(\d+) inliers=(\d+)',result.stdout)
        if match is None or not output.is_file(): raise RuntimeError('Missing geometry/image')
        na,nb,nm,ni = map(int,match.groups())
        geometry.append(dict(site=site,width=width,height=height,keypoints_a=na,keypoints_b=nb,
                             matches=nm,inliers=ni,inlier_pct=100*ni/nm,output=str(output.relative_to(ROOT))))
        print(f'[BENCHMARK] {site} {width}x{height}: {runs} measured runs; inliers {ni}/{nm}',flush=True)
    with (ROOT/'results/timing_v0.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=['site','run',*TIMING]);writer.writeheader();writer.writerows(rows)
    (ROOT/'results/geometry.json').write_text(json.dumps(geometry,indent=2),encoding='utf-8')
    (ROOT/'results/failures.json').write_text(json.dumps(failures,indent=2),encoding='utf-8')
    if failures: raise RuntimeError(f'{len(failures)} configurations failed; inspect results/failures.json and logs.')
    if len(rows)!=len(pairs)*runs: raise RuntimeError('Incomplete benchmark')
    print(f'BENCHMARK PASS: {len(rows)} timing rows; all configurations complete.')
    return geometry


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-only',action='store_true')
    args=parser.parse_args()
    exe=build()
    if not args.build_only:
        synthetic(exe);benchmark(exe)
