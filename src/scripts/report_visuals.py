"""Đồ thị và trực quan hóa cho notebook báo cáo, giữ đúng tỉ lệ và toàn bộ panorama.

Tác giả: Nhóm 17 TriCore; hỗ trợ trình bày bởi AI.

Ảnh chỉ được thu nhỏ *cho mục đích hiển thị trong notebook* (các tệp PNG trong results/stitched/
vẫn giữ nguyên độ phân giải gốc) giúp dung lượng notebook nhẹ, dễ nộp bài.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

DISPLAY_WIDTH = 1100  # px; giới hạn chiều rộng hiển thị


def _open(path, max_width=DISPLAY_WIDTH):
    with Image.open(path) as image:
        image = image.convert('RGB')
        full_size = image.size
        if image.width > max_width:
            image = image.resize((max_width, round(image.height*max_width/image.width)), Image.LANCZOS)
        return image.copy(), full_size


def show_stitch_case(left, right, panorama, title, details=''):
    """Hiển thị hai ảnh đầu vào tỉ lệ bằng nhau phía trên, một ảnh panorama toàn chiều rộng phía dưới."""
    a, a_size = _open(left, 700)
    b, b_size = _open(right, 700)
    path = Path(panorama) if panorama else None
    result, result_size = (None, None)
    if path is not None and path.is_file():
        result, result_size = _open(path, 1400)
    input_ratio = max(a.height/a.width, b.height/b.width)/2
    output_ratio = result.height/result.width if result else 0.22
    height = min(13, max(6, 12*(input_ratio+output_ratio)+1.4))
    figure = plt.figure(figsize=(12, height), layout='constrained', dpi=80)
    grid = figure.add_gridspec(2, 2, height_ratios=[input_ratio, output_ratio])
    for axis, image, size, label in [(figure.add_subplot(grid[0, 0]), a, a_size, 'A — trái'),
                                     (figure.add_subplot(grid[0, 1]), b, b_size, 'B — phải')]:
        axis.imshow(image, interpolation='bilinear', aspect='equal')
        axis.set_title(f'{label} | {size[0]}×{size[1]}', fontsize=10)
        axis.axis('off')
    axis = figure.add_subplot(grid[1, :])
    if result:
        axis.set_facecolor('#eeeeee')
        axis.imshow(result, interpolation='bilinear', aspect='equal')
        axis.set_title(f'Panorama đầy đủ | {result_size[0]}×{result_size[1]} (hiển thị thu nhỏ)', fontsize=10)
    else:
        axis.text(0.5, 0.5, 'Không có panorama hợp lệ — xem log, không dùng ảnh thay thế',
                  ha='center', va='center', transform=axis.transAxes, wrap=True)
    axis.axis('off')
    figure.suptitle(title + ('\n'+details if details else ''), fontsize=13)
    plt.show()
    plt.close(figure)
    return figure


def show_matches(left, right, matches_csv, title, max_lines=120, seed=7):
    """Vẽ các cặp match baseline: inliers (xanh) và outliers (đỏ) nối giữa ảnh A và B.

    Màu sắc chỉ thể hiện tính đồng thuận với ma trận H tìm được, không phải nhãn ground-truth.
    """
    data = np.genfromtxt(matches_csv, delimiter=',', names=True)
    data = np.atleast_1d(data)
    a, a_size = _open(left, 900)
    b, b_size = _open(right, 900)
    scale_a = a.width/a_size[0]
    scale_b = b.width/b_size[0]
    canvas = Image.new('RGB', (a.width+b.width, max(a.height, b.height)), 'white')
    canvas.paste(a, (0, 0)); canvas.paste(b, (a.width, 0))
    figure, axis = plt.subplots(figsize=(13, 13*canvas.height/canvas.width), layout='constrained', dpi=80)
    axis.imshow(canvas, interpolation='bilinear'); axis.axis('off')
    rng = np.random.default_rng(seed)
    inliers = data[data['inlier'] > 0]
    outliers = data[data['inlier'] == 0]
    for group, color in [(outliers, '#e53935'), (inliers, '#2e7d32')]:
        if len(group) == 0:
            continue
        chosen = group if len(group) <= max_lines else group[rng.choice(len(group), max_lines, replace=False)]
        for row in chosen:
            axis.plot([row['ax']*scale_a, a.width+row['bx']*scale_b],
                      [row['ay']*scale_a, row['by']*scale_b], '-', color=color, alpha=0.55, lw=0.8)
    axis.plot([], [], color='#2e7d32', label=f'inlier ({len(inliers)})')
    axis.plot([], [], color='#e53935', label=f'outlier ({len(outliers)})')
    axis.legend(loc='lower center', ncol=2, frameon=True)
    axis.set_title(f'{title} — tối đa {max_lines} đường/nhóm được vẽ', fontsize=11)
    plt.show(); plt.close(figure)


def show_image(path, max_width=1400):
    """Hiển thị ảnh PNG (có thể rất lớn) dạng thu nhỏ để giữ file notebook gọn nhẹ."""
    image, size = _open(path, max_width)
    figure, axis = plt.subplots(figsize=(12, 12*image.height/image.width), layout='constrained', dpi=80)
    axis.imshow(image); axis.axis('off')
    axis.set_title(f'{Path(path).name} | {size[0]}×{size[1]} (hiển thị thu nhỏ)', fontsize=10)
    plt.show(); plt.close(figure)


def draw_pipeline():
    """Sơ đồ khối pipeline 6 giai đoạn thể hiện cấu trúc song song dữ liệu."""
    stages = [('1  Tiền xử lý', 'xám + Gauss\nkhả tách'), ('2  Keypoint', 'Harris + NMS\n+ Top-K'),
              ('3  Mô tả', 'BRIEF-like\n256 bit'), ('4  So khớp', 'Hamming + Lowe\n+ cross-check'),
              ('5  Homography', 'DLT chuẩn hóa\n+ RANSAC'), ('6  Warp + blend', 'inverse warp\nsong tuyến + feather')]
    figure, axis = plt.subplots(figsize=(13, 4.2), dpi=90)
    axis.set_xlim(0, 13); axis.set_ylim(0, 4.2); axis.axis('off')
    colors = ['#d0e8ff'] * 3 + ['#ffe9c7'] * 3
    for index, ((name, body), color) in enumerate(zip(stages, colors)):
        x = 0.25 + index*2.15
        axis.add_patch(FancyBboxPatch((x, 1.2), 1.8, 1.5, boxstyle='round,pad=0.04', fc=color, ec='#37474f', lw=1.2))
        axis.text(x+0.9, 2.28, name, ha='center', va='center', fontsize=10, weight='bold')
        axis.text(x+0.9, 1.67, body, ha='center', va='center', fontsize=8.5)
        if index:
            axis.add_patch(FancyArrowPatch((x-0.33, 1.95), (x-0.02, 1.95), arrowstyle='-|>', mutation_scale=14, color='#37474f'))
    axis.text(3.35, 3.35, 'Stage 1–3: chạy độc lập trên từng ảnh (A và B)', ha='center', fontsize=10, color='#0d47a1')
    axis.plot([0.25, 6.45], [3.05, 3.05], color='#0d47a1', lw=2)
    axis.text(9.7, 3.35, 'Stage 4–6: cần dữ liệu của cả hai ảnh', ha='center', fontsize=10, color='#e65100')
    axis.plot([6.55, 12.9], [3.05, 3.05], color='#e65100', lw=2)
    axis.text(6.5, 0.55, 'Ảnh A (tham chiếu) và ảnh B → H (B→A) → panorama', ha='center', fontsize=10, style='italic')
    plt.show(); plt.close(figure)
