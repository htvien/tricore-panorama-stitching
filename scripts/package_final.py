#!/usr/bin/env python3
"""
scripts/package_final.py — Đóng gói tệp ZIP hoàn chỉnh để nộp bài và tải lên Google Colab
Tác giả: Nhóm 17 - TriCore (CSC14120)
"""

from pathlib import Path
import os
import sys
import zipfile

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

ROOT = Path(__file__).resolve().parents[1]


def package():
    out_dir = ROOT / 'outputs/colab'
    out_dir.mkdir(parents=True, exist_ok=True)

    # 0. Xóa các tệp Final.zip cũ theo yêu cầu người dùng
    for old_file in [ROOT / 'Group17_Final.zip', ROOT / 'Final.zip',
                     out_dir / 'Group17_Final.zip', out_dir / 'Final.zip']:
        if old_file.is_file():
            old_file.unlink()
            print(f"--> Đã xóa tệp cũ: {old_file.name}")

    zip_path = out_dir / 'Group17_FinalTerm.zip'

    entries = []

    # 1. Notebook
    nb_path = ROOT / 'notebook/Group17_FinalTerm.ipynb'
    if nb_path.is_file():
        entries.append((nb_path, 'notebook/Group17_FinalTerm.ipynb'))

    # 2. Thư mục mã nguồn và hạ tầng: src, include, scripts, tests, docs
    for folder in ['src', 'include', 'scripts', 'tests', 'docs']:
        for path in sorted((ROOT / folder).rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts:
                entries.append((path, path.relative_to(ROOT).as_posix()))

    # 3. Dữ liệu benchmark & synthetic
    for pattern in ['data/benchmark/*.jpg', 'data/benchmark/*.csv', 'data/benchmark/*.md',
                    'data/synthetic/*']:
        for path in sorted(ROOT.glob(pattern)):
            if path.is_file():
                entries.append((path, path.relative_to(ROOT).as_posix()))

    # 4. Tập tin cấu hình gốc
    for name in ['README.md', 'Makefile', 'requirements.txt', 'FINAL_PROJECT_PLAN.md',
                 'Final_Project_Requirements.md', 'data/README.md']:
        path = ROOT / name
        if path.is_file():
            entries.append((path, name))

    # Loại bỏ trùng lặp nếu có
    unique_entries = []
    seen_names = set()
    for src, name in entries:
        if name not in seen_names:
            seen_names.add(name)
            unique_entries.append((src, name))

    print(f"--> Đang nén {len(unique_entries)} tập tin vào {zip_path.name}...")
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for source, name in unique_entries:
            archive.write(source, name)

    # Kiểm tra tính toàn vẹn của tệp ZIP
    with zipfile.ZipFile(zip_path) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Lỗi tính toàn vẹn của tệp ZIP!")
        namelist = set(archive.namelist())
        assert 'src/main.cu' in namelist
        assert 'src/v1_pipeline.cu' in namelist
        assert 'src/v2_pipeline.cu' in namelist
        assert 'src/v3_pipeline.cu' in namelist
        assert 'Makefile' in namelist

    # Tạo bản sao ở thư mục gốc: Group17_FinalTerm.zip và FinalTerm.zip
    root_zip = ROOT / 'Group17_FinalTerm.zip'
    with open(zip_path, 'rb') as f_in, open(root_zip, 'wb') as f_out:
        f_out.write(f_in.read())

    # Tạo thêm bản sao FinalTerm.zip ở thư mục gốc và out_dir
    finalterm_root = ROOT / 'FinalTerm.zip'
    with open(zip_path, 'rb') as f_in, open(finalterm_root, 'wb') as f_out:
        f_out.write(f_in.read())

    finalterm_out = out_dir / 'FinalTerm.zip'
    with open(zip_path, 'rb') as f_in, open(finalterm_out, 'wb') as f_out:
        f_out.write(f_in.read())

    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"[THÀNH CÔNG] Đã tạo gói nén hoàn chỉnh ({size_mb:.2f} MiB):")
    print(f"  1. {root_zip}")
    print(f"  2. {finalterm_root}")
    print(f"  3. {zip_path}")
    print(f"  4. {finalterm_out}")
    return zip_path


if __name__ == '__main__':
    package()
