#!/usr/bin/env python3
"""
scripts/final_workflow.py — Quy trình điều phối build, kiểm thử, verify và benchmark cuối kỳ
Tác giả: Nhóm 17 - TriCore (CSC14120)
Đáp ứng toàn diện các tiêu chuẩn: FINAL_PROJECT_PLAN.md Mục 2, Mục 3 (P1, P7), Mục 4
"""

from pathlib import Path
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]

TIMING_COLUMNS = [
    'site', 'run', 'version', 'width', 'height',
    'stage1_ms', 'stage2_ms', 'stage3_ms', 'stage4_ms', 'stage5_ms', 'stage6_ms',
    'transfer_ms', 'total_ms', 'h2d_ms', 'd2h_ms', 'kernel_total_ms', 'gpu_name'
]

CORE_V0 = [
    'src/stb_impl.cpp',
    'src/v0_sequential.cpp', 'src/v0_stage1_3.cpp', 'src/v0_stage4_5.cpp',
    'src/v0_stage6.cpp', 'src/eval_homography.cpp', 'src/verify_dump.cpp'
]

CUDA_SOURCES = [
    'src/v1_pipeline.cu', 'src/v2_pipeline.cu', 'src/v3_pipeline.cu'
]


def run_cmd(args, show=True, must_succeed=True, echo=False, env_extra=None):
    portable = []
    for idx, val in enumerate(args):
        if idx and isinstance(val, Path) and val.is_absolute():
            try:
                val = val.relative_to(ROOT)
            except ValueError:
                pass
        portable.append(str(val))
    if echo:
        print('$', ' '.join(portable), flush=True)
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    res = subprocess.run(portable, cwd=ROOT, capture_output=True,
                         text=True, encoding='utf-8', errors='replace', env=env)
    if show or res.returncode != 0:
        print(res.stdout, end='')
        print(res.stderr, end='')
    if must_succeed:
        res.check_returncode()
    return res


def run_debug_command(cmd, version, dataset, resolution):
    """Hàm chẩn đoán lỗi chuyên sâu với CUDA_LAUNCH_BLOCKING=1 và in đầy đủ STDOUT/STDERR/Returncode."""
    env = os.environ.copy()
    env["CUDA_LAUNCH_BLOCKING"] = "1"
    print("\n" + "=" * 70)
    print(f"DEBUG {version} | {dataset} | {resolution}")
    print("=" * 70)
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=env
    )
    print("\n===== STDOUT =====")
    print(result.stdout)
    print("\n===== STDERR =====")
    print(result.stderr)
    print("\n===== RETURN CODE =====")
    print(result.returncode)
    if result.returncode != 0:
        print(f"[CẢNH BÁO LỖI] {version} thất bại tại {dataset} {resolution} (exit={result.returncode})")
    return result


def get_cpu_name():
    try:
        if sys.platform.startswith('linux'):
            for line in Path('/proc/cpuinfo').read_text(errors='replace').splitlines():
                if line.lower().startswith('model name'):
                    return line.split(':', 1)[1].strip()
        elif os.name == 'nt':
            out = subprocess.run(['powershell', '-NoProfile', '-Command',
                                  '(Get-CimInstance Win32_Processor).Name'],
                                 capture_output=True, text=True, timeout=20).stdout.strip()
            if out:
                return out.splitlines()[0].strip()
    except Exception:
        pass
    return platform.processor() or 'CPU'


def get_gpu_info():
    if shutil.which('nvidia-smi'):
        res = subprocess.run(['nvidia-smi', '--query-gpu=name,compute_cap,memory.total,driver_version',
                              '--format=csv,noheader'], capture_output=True, text=True)
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    return "No CUDA GPU detected / CPU fallback"


def build():
    print("=" * 70)
    print(" BẮT ĐẦU QUY TRÌNH BIÊN DỊCH & KIỂM THỬ NỀN TẢNG (BUILD & SMOKE TESTS)")
    print("=" * 70)

    # Thêm đường dẫn CUDA tiêu chuẩn vào PATH nếu có (đặc thù môi trường Google Colab / Linux)
    cuda_bin = Path('/usr/local/cuda/bin')
    if cuda_bin.is_dir() and str(cuda_bin) not in os.environ.get('PATH', ''):
        os.environ['PATH'] = f"{cuda_bin}:{os.environ.get('PATH', '')}"

    # 1. Tìm kiếm toàn diện trình biên dịch nvcc (ưu tiên cao nhất trên Colab / Linux GPU)
    compiler = None
    cuda_candidates = [
        '/usr/local/cuda/bin/nvcc',
        '/usr/bin/nvcc',
        shutil.which('nvcc'),
    ]
    for c in cuda_candidates:
        if c and Path(c).is_file():
            compiler = str(Path(c).resolve())
            break

    if compiler is None and Path('/usr/local').is_dir():
        for globbed in sorted(Path('/usr/local').glob('cuda*/bin/nvcc'), reverse=True):
            if globbed.is_file():
                compiler = str(globbed.resolve())
                break

    # 2. Nếu không có nvcc, fallback sang g++ / clang++
    if compiler is None:
        compiler = shutil.which('g++') or shutil.which('clang++')

    if compiler is None:
        raise RuntimeError("Cần cài đặt nvcc hoặc g++/clang++ trong PATH.")

    is_nvcc = Path(compiler).stem == 'nvcc'

    # Kiểm tra ràng buộc môi trường Google Colab: Bắt buộc phải có nvcc để thực thi CUDA V1, V2, V3
    in_colab = 'google.colab' in sys.modules or Path('/content').is_dir()
    if in_colab and not is_nvcc:
        raise RuntimeError(
            "\n" + "=" * 75 + "\n"
            "[LỖI CRITICAL] Không tìm thấy trình biên dịch CUDA (nvcc) trên Google Colab!\n"
            "Chương trình không thể thực thi V1, V2, V3 trên GPU nếu thiếu nvcc.\n"
            "Hướng dẫn khắc phục:\n"
            "  1. Vào menu Colab: Runtime -> Change runtime type.\n"
            "  2. Tại mục Hardware accelerator, chọn 'T4 GPU'.\n"
            "  3. Nhấn Save, sau đó chọn Runtime -> Restart session và chạy lại Cell 1.\n"
            "=" * 75
        )
    out_dir = ROOT / 'results/build'
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = '.exe' if os.name == 'nt' else ''
    binary = out_dir / ('stitch' + suffix)

    opt_flag = '-O3' if is_nvcc else '-O2'
    flags = [compiler, '-std=c++17', opt_flag, '-Iinclude', '-Isrc']
    if is_nvcc:
        flags += ['--fmad=false', '-Wno-deprecated-gpu-targets', '-DTRICORE_CUDA_AVAILABLE=1']
        all_sources = ['src/main.cu', *CORE_V0, *CUDA_SOURCES]
        run_cmd(flags + all_sources + ['-o', binary], echo=True)
    else:
        flags += ['-x', 'c++', '-DTRICORE_CUDA_AVAILABLE=0']
        all_sources = ['src/main.cu', *CORE_V0]
        run_cmd(flags + all_sources + ['-o', binary], echo=True)

    print(f"--> Biên dịch thành công binary chính: {binary}")

    # Chạy các bài kiểm tra đơn vị CPU
    print("\n--- Thực thi các bài kiểm tra hồi quy V0 & CLI ---")
    sweep_bin = out_dir / ('param_sweep' + suffix)
    cxx_flags = [compiler, '-std=c++17', '-O2', '-Iinclude', '-Isrc']
    if not is_nvcc:
        cxx_flags += ['-x', 'c++']
    run_cmd(cxx_flags + ['tests/param_sweep.cpp', *CORE_V0, '-o', sweep_bin])

    for name, srcs in [
        ('stage13_smoke_test', ['tests/stage13_smoke_test.cpp', 'src/v0_stage1_3.cpp']),
        ('stage45_test', ['tests/stage45_test.cpp', 'src/v0_stage4_5.cpp']),
        ('stage45_pipeline_test', ['tests/stage45_pipeline_test.cpp', *CORE_V0]),
        ('numerical_regression_test', ['tests/numerical_regression_test.cpp', *CORE_V0])
    ]:
        test_bin = out_dir / (name + suffix)
        run_cmd(cxx_flags + srcs + ['-o', test_bin])
        run_cmd([test_bin])
        print(f"  [PASS] {name}")

    run_cmd([sys.executable, 'tests/cli_regression_test.py', binary])
    print("  [PASS] CLI Regression Test")

    # Thu thập metadata môi trường
    gpu_str = get_gpu_info()
    code_hash = hashlib.sha256()
    for p in sorted((ROOT / 'src').glob('*')):
        if p.is_file():
            code_hash.update(p.name.encode())
            code_hash.update(p.read_bytes())

    env_info = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "platform": platform.platform(),
        "cpu": get_cpu_name(),
        "gpu": gpu_str,
        "compiler": compiler,
        "is_nvcc": is_nvcc,
        "compile_flags": ' '.join(flags),
        "source_sha256": code_hash.hexdigest()
    }
    (ROOT / 'results/environment.json').write_text(json.dumps(env_info, indent=2, ensure_ascii=False), encoding='utf-8')
    print("\n--- Thông tin môi trường thực thi ---")
    print(json.dumps(env_info, indent=2, ensure_ascii=False))
    return binary, is_nvcc


def verify_all_versions(binary, is_nvcc):
    print("\n" + "=" * 70)
    print(" KIỂM ĐỊNH TÍNH NHẤT QUÁN CÁC PHIÊN BẢN (TIER A / TIER B PARITY VERIFY)")
    print("=" * 70)
    sample_a = ROOT / 'data/benchmark/bedroom_left_1280.jpg'
    sample_b = ROOT / 'data/benchmark/bedroom_right_1280.jpg'
    dump_base = ROOT / 'results/dumps'
    dump_base.mkdir(parents=True, exist_ok=True)

    versions = [0]
    if is_nvcc:
        versions += [1, 2, 3]

    for v in versions:
        v_dump = dump_base / f'v{v}'
        out_pano = dump_base / f'pano_v{v}.png'
        print(f"--> Xuất hiện vật trung gian Version {v}...")
        run_cmd([binary, sample_a, sample_b, out_pano, '--version', str(v), '--runs', '1', '--dump', v_dump], show=False)

    verify_script = ROOT / 'src/scripts/verify_versions.py'
    report = {}
    if is_nvcc:
        for v in [1, 2, 3]:
            print(f"\n--- Đối chiếu V0 vs V{v} ---")
            res = run_cmd([sys.executable, verify_script, '--ref', dump_base / 'v0',
                           '--test', dump_base / f'v{v}', '--ref-name', 'V0', '--test-name', f'V{v}'],
                          must_succeed=False)
            report[f"V0_vs_V{v}"] = "PASS" if res.returncode == 0 else "FAIL"

    (ROOT / 'results/verify_all.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def benchmark_all(binary, is_nvcc, runs=5):
    print("\n" + "=" * 70)
    print(f" CHẠY BENCHMARK TOÀN DIỆN CÁC PHIÊN BẢN (RUNS = {runs})")
    print("=" * 70)
    sites = ['bedroom', 'classroom', 'sky', 'challenge']
    sizes = [(1280, 720), (1920, 1080), (3840, 2160)]
    versions = [0]
    if is_nvcc:
        versions += [1, 2, 3]

    timing_file = ROOT / 'results/timing_all.csv'
    timing_rows = []

    out_stitch_dir = ROOT / 'results/stitched'
    out_stitch_dir.mkdir(parents=True, exist_ok=True)

    for site in sites:
        for w, h in sizes:
            imgA = ROOT / f'data/benchmark/{site}_left_{w}.jpg'
            imgB = ROOT / f'data/benchmark/{site}_right_{w}.jpg'
            for v in versions:
                out_img = out_stitch_dir / f'{site}_v{v}_{w}.png'
                print(f"Benchmarking: {site:<10} | Cỡ {w}x{h} | Version {v} (1 warmup + {runs} runs)...", flush=True)
                res = run_cmd([binary, imgA, imgB, out_img, '--version', str(v), '--runs', str(runs)],
                              show=False, must_succeed=False)
                if res.returncode != 0:
                    print(f"\n" + "!" * 70)
                    print(f"  [ERROR CHI TIẾT] Thất bại tại: {site} | Cỡ {w}x{h} | Version {v}")
                    print(f"  Return code: {res.returncode}")
                    if res.stdout.strip():
                        print(f"  --- STDOUT ---\n{res.stdout}")
                    if res.stderr.strip():
                        print(f"  --- STDERR ---\n{res.stderr}")
                    print("!" * 70 + "\n")
                    continue

                run_idx = 0
                for line in res.stdout.splitlines():
                    if line.startswith('CSV,'):
                        run_idx += 1
                        parts = line.split(',')[1:]
                        timing_rows.append([site, run_idx, *parts])

    with open(timing_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(TIMING_COLUMNS)
        writer.writerows(timing_rows)

    expected_records = len(sites) * len(sizes) * len(versions) * runs
    print(f"\n--> Đã ghi nhận {len(timing_rows)} / {expected_records} bản ghi đo lường vào {timing_file}")
    if is_nvcc and len(timing_rows) == expected_records:
        print(f"[XÁC NHẬN] Đã thu thập trọn vẹn 100% dữ liệu benchmark ({expected_records} bản ghi: 4 bộ ảnh x 3 độ phân giải x 4 phiên bản x 5 runs).")
    elif is_nvcc:
        print(f"[CẢNH BÁO] Số bản ghi đo lường ({len(timing_rows)}) chưa đạt đủ số lượng kỳ vọng ({expected_records}).")


def profile_nsys(version=3, sample_left="data/benchmark/bedroom_left_1280.jpg",
                 sample_right="data/benchmark/bedroom_right_1280.jpg",
                 output_img="results/nsys_output_v3.png",
                 output_prefix="results/stitch_profile_v3"):
    """Thực thi profiling nâng cao với NVIDIA Nsight Systems (nsys) trên Version 3 (CUDA Streams)."""
    nsys_bin = shutil.which('nsys')
    if nsys_bin is None and Path('/usr/local/cuda/bin/nsys').is_file():
        nsys_bin = '/usr/local/cuda/bin/nsys'

    if not nsys_bin:
        print("[Cảnh báo] Không tìm thấy nsys profiler trong hệ thống.")
        return None

    binary = ROOT / 'results/build/stitch'
    suffix = '.exe' if os.name == 'nt' else ''
    if not binary.is_file():
        binary = ROOT / ('results/build/stitch' + suffix)

    out_prefix_path = ROOT / output_prefix
    out_prefix_path.parent.mkdir(parents=True, exist_ok=True)
    rep_file = ROOT / f"{output_prefix}.nsys-rep"

    profile_cmd = [
        str(nsys_bin), 'profile',
        '--trace=cuda,nvtx,osrt',
        f'--output={out_prefix_path}',
        '--force-overwrite=true',
        str(binary),
        str(ROOT / sample_left),
        str(ROOT / sample_right),
        str(ROOT / output_img),
        '--version', str(version),
        '--runs', '1'
    ]
    print(f"--> Đang chạy profiling Version {version} với Nsight Systems...")
    run_cmd(profile_cmd, echo=True)

    print("\n--> Đang trích xuất thống kê nsys stats...")
    stats_cmd = [str(nsys_bin), 'stats', str(rep_file)]
    run_cmd(stats_cmd, echo=True)

    return rep_file


def main():
    import argparse
    parser = argparse.ArgumentParser(description="TriCore Final Project Build, Verify, Benchmark & Profile Workflow")
    parser.add_argument("--build-only", action="store_true", help="Only build binaries and run regression tests")
    parser.add_argument("--verify-only", action="store_true", help="Build and run version parity verification")
    parser.add_argument("--runs", type=int, default=5, help="Number of timed benchmark runs per configuration")
    args = parser.parse_args()

    binary, is_nvcc = build()
    if args.build_only:
        return
    verify_all_versions(binary, is_nvcc)
    if args.verify_only:
        return
    benchmark_all(binary, is_nvcc, runs=args.runs)
    print("\n" + "=" * 70)
    print(" TOÀN BỘ QUY TRÌNH BUILD, VERIFY VÀ BENCHMARK ĐÃ HOÀN TẤT THÀNH CÔNG!")
    print("=" * 70)


if __name__ == '__main__':
    main()
