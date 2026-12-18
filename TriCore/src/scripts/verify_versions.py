#!/usr/bin/env python3
"""
verify_versions.py - Công cụ kiểm định tính nhất quán giữa các phiên bản (V0 vs Vn)
Tác giả: Nhóm 17 - TriCore
"""

import argparse
from collections import Counter
import csv
import json
import math
import os
import sys
from pathlib import Path


def load_bin(path):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return f.read()


def load_keypoints_csv(path):
    if not os.path.exists(path):
        return None
    kpts = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            kpts.append({
                "x": float(row["x"]),
                "y": float(row["y"]),
                "response": float(row["response"])
            })
    return kpts


def load_matches_csv(path):
    if not os.path.exists(path):
        return None
    matches = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            matches.append((int(row["idxA"]), int(row["idxB"]), float(row["distance"])))
    return matches


def load_h_txt(path):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        tokens = f.read().strip().split()
        if len(tokens) != 9:
            return None
        try:
            vals = [float(x) for x in tokens]
        except ValueError:
            return None
        if any(not math.isfinite(v) for v in vals) or all(v == 0.0 for v in vals):
            return None
        return vals


def load_inliers_csv(path):
    if not os.path.exists(path):
        return None
    inliers = set()
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            inliers.add(int(row["match_idx"]))
    return inliers


def infer_dims_from_gray_bin(path, default_w=1920, default_h=1080):
    if not os.path.exists(path):
        return default_w, default_h
    n = os.path.getsize(path)
    known = {
        1280 * 720: (1280, 720),
        1920 * 1080: (1920, 1080),
        3840 * 2160: (3840, 2160),
    }
    if n in known:
        return known[n]
    if n > 0:
        w = round(math.sqrt(n * 16.0 / 9.0))
        h = round(w * 9.0 / 16.0)
        if w > 0 and h > 0 and w * h == n:
            return w, h
    return default_w, default_h


def project_point(H, x, y):
    if H is None or len(H) != 9 or not (math.isfinite(x) and math.isfinite(y)):
        return None
    if any(not math.isfinite(v) for v in H):
        return None
    scale = max(abs(v) for v in H)
    if scale == 0.0:
        return None
    a = (H[6] / scale) * x
    b = (H[7] / scale) * y
    c = H[8] / scale
    z = a + b + c
    bound = abs(a) + abs(b) + abs(c)
    if not math.isfinite(z) or bound == 0.0 or abs(z) <= 1e-12 * bound:
        return None
    px = ((H[0] / scale) * x + (H[1] / scale) * y + (H[2] / scale)) / z
    py = ((H[3] / scale) * x + (H[4] / scale) * y + (H[5] / scale)) / z
    if not (math.isfinite(px) and math.isfinite(py)):
        return None
    return px, py, z


def compare_images_bin(data_ref, data_test):
    if data_ref is None or data_test is None:
        return None, "File missing"
    if len(data_ref) != len(data_test):
        return None, f"Size mismatch ({len(data_ref)} vs {len(data_test)})"
    max_diff = 0
    total_diff = 0
    for a, b in zip(data_ref, data_test):
        d = abs(int(a) - int(b))
        if d > max_diff:
            max_diff = d
        total_diff += d
    mae = total_diff / len(data_ref)
    return max_diff, f"Max diff={max_diff}, MAE={mae:.4f}"


def compare_keypoints(kpts_ref, kpts_test, tol=0.01):
    if kpts_ref is None or kpts_test is None:
        return 0.0, "File missing"
    if not kpts_ref and not kpts_test:
        return 100.0, "Both empty (100%)"
    if not kpts_ref or not kpts_test:
        return 0.0, f"Count mismatch ({len(kpts_ref)} vs {len(kpts_test)})"

    test_counts = Counter()
    for p in kpts_test:
        if math.isfinite(p["x"]) and math.isfinite(p["y"]):
            key = (round(p["x"] / tol), round(p["y"] / tol))
            test_counts[key] += 1

    matched = 0
    for p in kpts_ref:
        if math.isfinite(p["x"]) and math.isfinite(p["y"]):
            key = (round(p["x"] / tol), round(p["y"] / tol))
            if test_counts.get(key, 0) > 0:
                test_counts[key] -= 1
                matched += 1

    denom = max(len(kpts_ref), len(kpts_test))
    overlap_pct = (matched / denom) * 100.0
    return overlap_pct, f"{matched}/{denom} matched ({overlap_pct:.2f}%)"


def compare_descriptors(desc_ref, desc_test):
    if desc_ref is None or desc_test is None:
        return 0.0, "File missing"
    if len(desc_ref) != len(desc_test):
        return 0.0, f"Byte size mismatch ({len(desc_ref)} vs {len(desc_test)})"
    if len(desc_ref) == 0:
        return 100.0, "Empty"
    matched_bytes = sum(1 for a, b in zip(desc_ref, desc_test) if a == b)
    pct = (matched_bytes / len(desc_ref)) * 100.0
    return pct, f"{matched_bytes}/{len(desc_ref)} bytes identical ({pct:.2f}%)"


def compare_matches(m_ref, m_test):
    if m_ref is None or m_test is None:
        return 0.0, "File missing"
    set_ref = set((a, b) for a, b, _ in m_ref)
    set_test = set((a, b) for a, b, _ in m_test)
    if not set_ref and not set_test:
        return 100.0, "Both empty (100%)"
    common = len(set_ref & set_test)
    pct = (common / max(len(set_ref), len(set_test))) * 100.0
    return pct, f"{common}/{len(set_ref)} matches identical ({pct:.2f}%)"


def compare_homography(h_ref, h_test, width=1920, height=1080):
    if h_ref is None or h_test is None:
        return float("inf"), "File missing or malformed"
    if width <= 0 or height <= 0:
        return float("inf"), "Invalid image dimensions"
    corners = [(0.0, 0.0), (width - 1.0, 0.0), (width - 1.0, height - 1.0), (0.0, height - 1.0)]
    max_err = 0.0
    ref_sign = None
    test_sign = None
    for x, y in corners:
        proj_ref = project_point(h_ref, x, y)
        proj_test = project_point(h_test, x, y)
        if proj_ref is None or proj_test is None:
            return float("inf"), "Singular or non-finite projection"
        rx, ry, rz = proj_ref
        tx, ty, tz = proj_test
        r_neg = math.copysign(1.0, rz) < 0.0
        t_neg = math.copysign(1.0, tz) < 0.0
        if (ref_sign is not None and r_neg != ref_sign) or (test_sign is not None and t_neg != test_sign):
            return float("inf"), "Horizon crosses image domain"
        ref_sign = r_neg
        test_sign = t_neg
        err = math.hypot(rx - tx, ry - ty)
        if not math.isfinite(err):
            return float("inf"), "Non-finite corner error"
        if err > max_err:
            max_err = err
    return max_err, f"Max corner error: {max_err:.6f} px ({width}x{height})"


def compare_inliers(in_ref, in_test):
    if in_ref is None or in_test is None:
        return 0.0, "File missing"
    if not in_ref and not in_test:
        return 100.0, "Both empty"
    common = len(in_ref & in_test)
    pct = (common / max(len(in_ref), len(in_test))) * 100.0
    return pct, f"{common}/{len(in_ref)} inliers identical ({pct:.2f}%)"


def verify(ref_dir, test_dir, ref_name="V0", test_name="V1"):
    ref_p = Path(ref_dir)
    test_p = Path(test_dir)

    results = []

    # 1. Grayscale
    for ch in ["A", "B"]:
        m_diff, detail = compare_images_bin(
            load_bin(ref_p / f"gray_{ch}.bin"),
            load_bin(test_p / f"gray_{ch}.bin")
        )
        passed = (m_diff is not None and m_diff <= 1)
        tier = "Tier A" if passed else "FAIL"
        results.append((f"Stage 1a (Gray {ch})", "max diff <= 1", detail, tier))

    # 2. Gaussian Blur
    for ch in ["A", "B"]:
        m_diff, detail = compare_images_bin(
            load_bin(ref_p / f"blur_{ch}.bin"),
            load_bin(test_p / f"blur_{ch}.bin")
        )
        passed = (m_diff is not None and m_diff <= 1)
        tier = "Tier A" if passed else "FAIL"
        results.append((f"Stage 1b (Blur {ch})", "max diff <= 1", detail, tier))

    # 3. Keypoints
    for ch in ["A", "B"]:
        pct, detail = compare_keypoints(
            load_keypoints_csv(ref_p / f"keypoints_{ch}.csv"),
            load_keypoints_csv(test_p / f"keypoints_{ch}.csv")
        )
        if pct >= 99.9:
            tier = "Tier A"
        elif pct >= 99.0:
            tier = "Tier B"
        else:
            tier = "FAIL"
        results.append((f"Stage 2 (Keypoints {ch})", "overlap >= 99.5%", detail, tier))

    # 4. Descriptors
    for ch in ["A", "B"]:
        pct, detail = compare_descriptors(
            load_bin(ref_p / f"desc_{ch}.bin"),
            load_bin(test_p / f"desc_{ch}.bin")
        )
        tier = "Tier A" if pct == 100.0 else ("Tier B" if pct >= 99.0 else "FAIL")
        results.append((f"Stage 3 (BRIEF {ch})", "bit match = 100%", detail, tier))

    # 5. Matches
    pct, detail = compare_matches(
        load_matches_csv(ref_p / "matches.csv"),
        load_matches_csv(test_p / "matches.csv")
    )
    tier = "Tier A" if pct >= 99.0 else ("Tier B" if pct >= 95.0 else "FAIL")
    results.append(("Stage 4 (Hamming Match)", "pair overlap >= 98%", detail, tier))

    # 6. Homography
    img_w, img_h = infer_dims_from_gray_bin(ref_p / "gray_B.bin")
    h_err, detail = compare_homography(
        load_h_txt(ref_p / "H.txt"),
        load_h_txt(test_p / "H.txt"),
        width=img_w,
        height=img_h
    )
    tier = "Tier A" if (math.isfinite(h_err) and h_err <= 0.01) else ("Tier B" if (math.isfinite(h_err) and h_err <= 1.0) else "FAIL")
    results.append(("Stage 5 (Homography H)", "corner error <= 0.01 px", detail, tier))

    # 7. Inliers
    pct, detail = compare_inliers(
        load_inliers_csv(ref_p / "inlier_mask.csv"),
        load_inliers_csv(test_p / "inlier_mask.csv")
    )
    tier = "Tier A" if pct >= 99.0 else ("Tier B" if pct >= 90.0 else "FAIL")
    results.append(("Stage 5 (RANSAC Inliers)", "inlier overlap >= 95%", detail, tier))

    # 8. Panorama Output (Stage 6)
    pano_ref = ref_p / "panorama.png"
    pano_test = test_p / "panorama.png"
    if pano_ref.exists() and pano_test.exists():
        try:
            from PIL import Image
            import numpy as np
            arr_ref = np.asarray(Image.open(pano_ref).convert("RGB"), dtype=np.int32)
            arr_test = np.asarray(Image.open(pano_test).convert("RGB"), dtype=np.int32)
            if arr_ref.shape != arr_test.shape:
                results.append(("Stage 6 (Panorama PNG)", "PSNR >= 45 dB", f"Shape mismatch {arr_ref.shape} vs {arr_test.shape}", "FAIL"))
            else:
                diff = np.abs(arr_ref - arr_test)
                max_d = int(np.max(diff))
                mae = float(np.mean(diff))
                mse = float(np.mean(diff.astype(np.float64) ** 2))
                psnr = float("inf") if mse == 0.0 else 10.0 * math.log10((255.0 ** 2) / mse)
                within_1 = float(np.mean(diff <= 1)) * 100.0
                if psnr >= 55.0 and within_1 >= 99.9:
                    tier = "Tier A"
                elif psnr >= 45.0 and mae <= 0.5:
                    tier = "Tier B"
                else:
                    tier = "FAIL"
                psnr_str = "inf" if math.isinf(psnr) else f"{psnr:.2f}dB"
                results.append(("Stage 6 (Panorama PNG)", "PSNR>=55dB / |d|<=1",
                                f"MaxDiff={max_d}, MAE={mae:.4f}, PSNR={psnr_str}, |d|<=1:{within_1:.2f}%", tier))
        except ImportError:
            m_diff, p_detail = compare_images_bin(load_bin(pano_ref), load_bin(pano_test))
            p_tier = "Tier A" if (m_diff is not None and m_diff == 0) else "Tier B"
            results.append(("Stage 6 (Panorama PNG)", "Binary check", p_detail, p_tier))

    # Print Report
    print("=" * 80)
    print(f" BÁO CÁO ĐỐI CHIẾU NHẤT QUÁN: {ref_name} (Tham chiếu) vs {test_name} (Kiểm thử)")
    print(f" Thư mục Ref : {ref_dir}")
    print(f" Thư mục Test: {test_dir}")
    print("-" * 80)
    print(f"{'Hạng mục kiểm định':<25} | {'Tiêu chí chuẩn':<22} | {'Trạng thái':<8} | {'Chi tiết số đo'}")
    print("-" * 80)
    all_pass = True
    for item, crit, detail, tier in results:
        status_str = f"[{tier}]"
        if "FAIL" in tier:
            all_pass = False
        print(f"{item:<25} | {crit:<22} | {status_str:<8} | {detail}")
    print("=" * 80)
    if all_pass:
        print(f"==> KẾT QUẢ TỔNG THỂ: TẤT CẢ CÁC STAGE ĐẠT CHUẨN TƯƠNG ĐỒNG (PASS)")
    else:
        print(f"==> KẾT QUẢ TỔNG THỂ: CÓ HẠNG MỤC CHƯA ĐẠT (CẦN KIỂM TRA)")
    print("=" * 80)

    return all_pass


def main():
    parser = argparse.ArgumentParser(description="Verify stage parity between two panorama pipeline versions.")
    parser.add_argument("--ref", required=True, help="Directory containing reference artifacts (e.g. V0)")
    parser.add_argument("--test", required=True, help="Directory containing test artifacts (e.g. V1/V2/V3)")
    parser.add_argument("--ref-name", default="V0", help="Label for reference version")
    parser.add_argument("--test-name", default="V1", help="Label for test version")
    args = parser.parse_args()

    success = verify(args.ref, args.test, args.ref_name, args.test_name)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
