# KẾ HOẠCH HOÀN THIỆN FINAL PROJECT — Panorama Stitching (CSC14120)
**Nhóm 17 – TriCore** · Repo: `tricore-panorama-stitching` · Tài liệu này dành cho **AI agent của nhóm** (và 3 thành viên) để làm tiếp từ V0 đến bản nộp cuối.

> Tài liệu được lập dựa trên: đề Final Project (PDF), `README.md` của repo, và notebook `Group17_Midterm.ipynb` (đã đọc cả output đã lưu).
> **Chưa đọc trực tiếp các file trong `src/`** → mọi chỗ ghi *"[XÁC NHẬN]"* nghĩa là agent phải mở code kiểm tra trước khi làm, không được suy đoán.
> Ngày deadline chưa có trong tài liệu: điền vào mục [0.4](#04-mốc-thời-gian) rồi chia lùi.

---

## 0. HƯỚNG DẪN CHO AI AGENT

### 0.1 Mục tiêu cuối cùng
Nộp đủ 4 nhóm sản phẩm theo đề (mục 5.1): **(1)** Notebook `.ipynb` chạy được bằng *Run all* trên Colab GPU mới + bản PDF; **(2)** Source code + README đầy đủ; **(3)** Slides; **(4)** Video YouTube Unlisted 20–30 phút (link ghi trong notebook và README).
Phải có **≥ 4 phiên bản: V0 (CPU), V1 (CUDA cơ bản), V2, V3 (tối ưu, mỗi bản đúng 1 ý tưởng chính)**; V4+ là tùy chọn.

### 0.2 Quy tắc bất biến (vi phạm = mất điểm hoặc 0 điểm)
| # | Quy tắc | Lý do (theo đề) |
|---|---|---|
| R1 | **Không bịa/sửa tay số liệu hay ảnh.** Mọi số trong text phải đến từ output cell của notebook (dùng f-string/`display(Markdown(...))` sinh số từ DataFrame, không gõ tay). | "Fabricated or edited results → zero". |
| R2 | **Cùng thuật toán và tham số ở mọi phiên bản** (K=2000, NMS 5×5, patch 31, ratio 0.75, cross-check, RANSAC 2000/3px/0.99, seed cố định, feathering…). Không chỉnh tham số riêng cho từng version. | Timing so sánh phải công bằng. |
| R3 | **Mỗi version tối ưu chỉ có 1 ý tưởng chính**, kế thừa tối ưu của version trước (trừ khi giải thích vì sao bỏ). | Đề mục 3. |
| R4 | **Mỗi tối ưu phải được dẫn dắt bởi số đo** (per-stage timing + Nsight). Không chọn tối ưu rồi mới tìm số để biện minh. | Đề mục 3, 5.2. |
| R5 | **Mỗi version phải khớp V0** theo tiêu chí ở [mục 4](#4-tiêu-chí-nhất-quán-với-v0-consistency) và có output verify lưu trong notebook. | Đề mục 3. |
| R6 | Version chậm hơn version trước vẫn được chấp nhận **nếu phân tích trung thực**. Không giấu kết quả xấu. | Đề mục 3. |
| R7 | **Đo thời gian đúng quy tắc** (mục 2.2): CUDA events, warm-up, ≥5 lượt, đúng GPU/Colab session, in tên GPU. Không tính đọc/ghi ảnh. | Đề mục 4.2. |
| R8 | **Cả 3 thành viên phải giải thích và sửa được mọi đoạn code** trong vấn đáp. Agent viết code theo từng chunk nhỏ, có comment "vì sao", và sinh kèm ghi chú giải thích cho người phụ trách stage đó. | Đề mục 6. |
| R9 | **Cập nhật khai báo AI** trong References (hiện chỉ ghi ChatGPT, GitHub Copilot — nếu dùng thêm Claude/agent khác thì phải ghi đúng công cụ + mục đích). | Đề mục 6. |
| R10 | **Không tối ưu lén V0.** V0 là baseline đã công bố ở giữa kỳ. Nếu sửa V0 thì phải chạy lại toàn bộ benchmark V0 và ghi rõ trong notebook (xem P0.5). | Tính trung thực của speedup. |
| R11 | Code từ ngoài (CUB, Thrust, CUDA samples, bài blog…) phải **cite ngay tại chỗ dùng** và trong References. | Đề mục 6. |

### 0.3 Cách làm việc với repo
- Làm theo nhánh: `feat/v1-<stage>`, `feat/v2-<idea>`, `feat/v3-<idea>`; merge vào `main` chỉ khi test + verify pass.
- Mỗi commit nhỏ, message nêu stage + version. Không commit ảnh kết quả lớn, ZIP, `results/build`.
- Sau mỗi phase: chạy `python src/scripts/midterm_workflow.py --build-only` (test V0 không được hỏng) + test mới của GPU.
- Khi gặp điều không chắc về code hiện tại → đọc code, ghi vào `docs/notes/decisions.md` (mục "Quyết định" có ngày + lý do). Notebook sẽ trích lại các quyết định này.

### 0.4 Mốc thời gian
| Mốc | Ngày | Ghi chú |
|---|---|---|
| Deadline nộp (notebook + code + slides) | `[điền]` | |
| Thời điểm đóng băng code (code freeze) | `[điền = deadline − 4 ngày]` | Sau đó chỉ chạy benchmark cuối + viết báo cáo |
| Quay video | `[điền = deadline − 2 ngày]` | Cần ≥ 1 lần quay lại dự phòng |
| Hạn chốt V1 chạy đúng (verify pass) | `[điền]` | Rủi ro lớn nhất — làm sớm |

---

## 1. HIỆN TRẠNG VÀ KHOẢNG TRỐNG

### 1.1 Đã có (từ midterm)
- **V0 CPU đơn luồng**, 6 stage, đã benchmark 4 cặp × 3 cỡ × (1 warm-up + 5 đo) = 60 dòng; test đơn vị Stage 1–3, 4–5, regression số học, CLI, synthetic (translation 8.6e-11 px; projective max corner 0.515 px).
- CLI `./stitch <A> <B> <out> --version <N> [--runs N] [--projection planar|cylindrical]`; `src/main.cu`, `versions.h`, `cuda_utils.cuh` đã có khung (V1+ hiện bị CLI từ chối).
- Dataset 24 JPEG (bedroom, classroom, sky, challenge), gallery V0, phân tích độ nhạy tham số, Amdahl, planar vs cylindrical (Phụ lục B).

### 1.2 Số liệu V0 cần nhớ (Colab Xeon 2.20 GHz, g++ 13.3 `-O2`, trung bình 4 cặp)
| Cỡ | End-to-end | S1 blur | S2 keypoint | S3 BRIEF | S4 match | S5 RANSAC | S6 warp+blend |
|---|---:|---:|---:|---:|---:|---:|---:|
| Small 1280×720 | 601.75 ms | 70.86 | 103.53 | 13.30 | 58.94 | 1.62 | 353.49 |
| Medium 1920×1080 | 1683.21 ms | 194.30 | 301.40 | 18.94 | 73.80 | 2.74 | 1092.04 |
| Large 3840×2160 | 4945.34 ms | 692.45 | 1067.01 | 20.36 | 85.51 | 7.37 | 3072.64 |

- Tỉ trọng toàn bộ: **S6 62.5% · S2 20.4% · S1 13.2% · S4 3.0% · S3 0.7% · S5 0.2%**.
- S6 tỉ lệ với **số pixel canvas** (Pearson r = 0.994); canvas lớn nhất: sky Large **12244×6135 ≈ 75.1 Mpx ≈ 225 MB** RGB8.
- Khối lượng truyền (trung bình 4 cặp): H2D 5.3 / 11.9 / 47.5 MiB; D2H 14.6 / 40.8 / 127.8 MiB (Small/Medium/Large). Với V1+, **truyền dữ liệu và cấp phát canvas sẽ là chi phí đáng kể** vì tính toán GPU rất nhanh.
- Timing V0 trên Colab **dao động lớn** (CV tối đa 25.7% tại classroom 1920). Số liệu so sánh cuối phải đo **lại V0 cùng session với GPU** (xem P7).

### 1.3 Khoảng trống so với đề cuối kỳ
| Hạng mục đề yêu cầu | Trạng thái | Việc cần làm |
|---|---|---|
| V1 (mọi stage trên GPU) | Chưa có | P2–P3 |
| ≥ 2 bản tối ưu, mỗi bản 1 ý tưởng, có bằng chứng profiling | Chưa có | P4–P6 |
| Timing: per-stage, total kernel, H2D/D2H, end-to-end; speedup vs V0 **và** vs version trước, mọi cỡ | Chỉ có CPU | P1, P7 |
| In tên GPU với mọi kết quả; cùng GPU & cùng session | Chưa | P1, P7 |
| Profiling Nsight Systems/Compute cho mỗi bản tối ưu | Chưa | P3–P6 |
| Notebook theo cấu trúc 10 mục của đề (5.2) | Đang theo cấu trúc midterm | P8 |
| Run all trên **Colab GPU mới**, không thao tác tay ngoài upload dataset | Đang cần upload ZIP code + chưa có GPU | P0.4, P8 |
| Gallery: ảnh đề cho + ảnh nhóm + ≥ 1 failure case có giải thích | Có 4 cặp; failure case = `challenge` | P9 |
| README đủ: setup, CUDA version, compile, ví dụ chạy, phần cứng, output kỳ vọng, link video | README hiện thiên về midterm | P10 |
| Slides, video 20–30 phút (4 phần theo thời lượng đề) | Chưa | P10 |

### 1.4 Mâu thuẫn tài liệu cần sửa ngay (P0)
- **Vị trí chụp `sky` không nhất quán**: README ghi *"tầng 11 một tòa nhà KTX Khu B"*, notebook mục VI.3/VII ghi *"tầng 3, tòa A15, KTX Khu A"*. Nhóm xác nhận sự thật rồi sửa **tất cả** nơi (README, notebook, `data/README.md`, manifest nếu có).
- Notebook VII.1 có câu "mô tả ở mục 3.5.7" (mã mục của đề midterm) → sửa thành tham chiếu mục mới.
- Bảng truyền dữ liệu có cột tên `MB` nhưng tính theo 2^20 → đổi nhãn `MiB`.
- Tên cột Amdahl: chỉ dùng cho giải thích; sau V1 phải thay bằng **p đo thực** (xem P3).

---

## 2. NGUYÊN TẮC KỸ THUẬT CHUNG

### 2.1 Thiết kế chương trình
- **Giữ 1 binary `stitch`**, `--version 0|1|2|3[|4]`. Mỗi version là một đường code riêng: `src/v1_*.cu`, `src/v2_*.cu`… dùng chung `common.h`, `Params`, loader ảnh.
- Build: `nvcc -O3 -std=c++17 -arch=native` (nvcc ≥ 11.6) **[XÁC NHẬN]**; nếu không hỗ trợ `native` thì lấy compute capability từ `nvidia-smi --query-gpu=compute_cap --format=csv,noheader` → `-gencode`. Giữ đường build `g++` fallback để V0 vẫn chạy khi không có nvcc (đang là hành vi của `midterm_workflow.py`).
- Bọc mọi CUDA call bằng `CUDA_CHECK`; sau mỗi launch `cudaGetLastError()`; chế độ `--debug-sync` đồng bộ sau mỗi kernel để định vị lỗi.
- **Parity số học (quan trọng cho R5):**
  - Build V1 với `--fmad=false` để tránh FMA làm lệch bit so với V0 (g++ x86-64 mặc định không fuse FMA). Nếu V2+ bật lại FMA/fast-math thì coi đó là *một ý tưởng tối ưu riêng* ("computation") và kiểm tra theo tolerance.
  - Trọng số Gauss, mẫu BRIEF (256 cặp điểm) tính/đọc **trên host bằng đúng code V0** rồi copy lên `__constant__`.
  - Giữ **đúng thứ tự phép cộng** trong Sobel/tensor/Gauss như V0 ở V1.
- **Quản lý bộ nhớ:** cấp phát buffer ở V1 trong vùng đo end-to-end (V0 cũng tính cấp phát vào `total_ms`) để so sánh công bằng; "buffer pool/preallocate" nếu dùng sẽ là một ý tưởng tối ưu riêng và phải nêu rõ.
- Canvas có guard "excessive canvas" như V0; kiểm tra thêm `cudaMemGetInfo` trước khi cấp phát để lỗi rõ ràng thay vì crash.

### 2.2 Quy tắc đo (đề mục 4.2)
- **Mỗi stage đo bằng `cudaEventRecord`/`cudaEventElapsedTime`**, event bao quanh stage (không dùng `chrono` quanh kernel async nếu chưa sync).
- Tách riêng: `stageN_ms` (chỉ kernel/tính toán GPU), `h2d_ms`, `d2h_ms`, `transfer_ms = h2d + d2h`, `kernel_total_ms = Σ stageN_ms`, `total_ms` (end-to-end bằng chrono + `cudaDeviceSynchronize()` ở hai đầu, **không gồm đọc/ghi file**).
- 1 warm-up (loại context + first-launch) + **≥ 5** lượt đo; báo **mean, min, std**; nếu CV lớn báo thêm median.
- Dòng CSV hiện có: `CSV,<version>,<w>,<h>,<s1>..<s6>,<transfer_ms>,<total_ms>` → **giữ nguyên thứ tự**, chỉ **thêm cột cuối** (`h2d_ms,d2h_ms,kernel_total_ms,gpu_name`) và cập nhật parser + test CLI. In `GPU: <name> | CC | VRAM | driver | CUDA runtime` ở đầu mỗi lần chạy và lưu vào `environment.json`.
- Speedup: `S_vs_V0 = total_V0 / total_Vn` và `S_vs_prev = total_V(n-1) / total_Vn`, **cho từng cỡ và từng cặp**, kèm bảng speedup riêng cho "kernel-only" (loại transfer) để thấy ảnh hưởng PCIe.
- **Mọi version trong cùng bảng phải đo cùng 1 session Colab, cùng GPU** (kể cả V0). Viết hàm `run_all_versions()` chạy tuần tự V0→V3 trong **cùng 1 cell**, in tên GPU.

### 2.3 Hạ tầng verify (làm trước khi viết kernel)
Thêm cờ `--dump <dir>` (ngoài vùng đo) để mọi version xuất: `gray.bin`, `blur.bin`, `harris.bin` (tùy chọn), `keypoints_{A,B}.csv`, `desc_{A,B}.bin`, `matches.csv`, `H.txt`, `inlier_mask.csv`, `panorama.png`. Viết `src/scripts/verify_versions.py --ref 0 --test N` so sánh từng artefact theo bảng ở mục 4 và in PASS/FAIL + số liệu. Notebook gọi script này và hiển thị bảng kết quả.

---

## 3. LỘ TRÌNH THEO PHASE

Phân công gốc theo midterm: **Tuấn** = Stage 1–3; **Quốc** = Stage 4–5 + correctness/Amdahl; **Viên** = Stage 6 + hạ tầng (CLI, benchmark, Colab, notebook). Bảng dưới là đề xuất mặc định — **xác nhận lại với kế hoạch V1–V3 ở mục II.2 của notebook giữa kỳ** và điều chỉnh sau khi có profiling.

### P0 — Chuẩn bị & audit (1–2 ngày)
- [ ] **P0.1** Đọc toàn bộ `src/` (đặc biệt `common.h`, `v0_stage*.cpp`, `main.cu`, `cuda_utils.cuh`, `versions.h`) và ghi vào `docs/notes/v0-contract.md`: kiểu dữ liệu từng buffer, thứ tự duyệt, công thức chính xác (Sobel, tensor, Harris, NMS so sánh `>` hay `>=`, ngưỡng, tie-break Top-K, BRIEF pattern + seed, tie-break Hamming, logic dừng sớm RANSAC, công thức feather, quy ước làm tròn bilinear). **Đây là "hợp đồng" mà GPU phải theo.**
- [ ] **P0.2** Sửa các mâu thuẫn ở mục 1.4.
- [ ] **P0.3** Smoke test môi trường Colab GPU: chạy `nvidia-smi`, `nvcc --version`, biên dịch 1 kernel `hello`, kiểm tra `nsys` và `ncu` có sẵn/chạy được không (ghi lại kết quả — nếu `ncu` báo lỗi quyền counter thì chuyển sang phương án dự phòng ở mục 5).
- [ ] **P0.4** **Sửa luồng Run-all**: đề chỉ cho phép thao tác tay là *upload dataset*. Notebook midterm hiện bắt upload ZIP chứa cả code. Phương án đề xuất: (a) đưa repo sang **public** (hoặc dùng release/Deploy token) để `git clone` trong cell đầu; (b) dataset tải bằng `gdown` từ Drive (link phải để "Anyone with the link"; kiểm tra bằng tài khoản ẩn danh); (c) giữ upload ZIP làm phương án dự phòng. Ghi quyết định vào `docs/notes/decisions.md`.
- [ ] **P0.5** **Audit baseline V0**: tìm chỗ V0 phí rõ ràng (khởi tạo canvas 2 lần, cấp phát trong vòng lặp pixel, `pow`/chia double dư, copy ảnh thừa). Nếu sửa → chạy lại toàn bộ benchmark V0 và ghi trong notebook; nếu không sửa → ghi rõ "V0 chưa micro-optimize, `-O2`, đơn luồng" để hội đồng không nghi ngờ speedup bị thổi phồng.
- [ ] **P0.6** Tạo `docs/notes/decisions.md`, `results/README.md` cập nhật cấu trúc output cho V1–V3.
- **DoD:** hợp đồng V0 viết xong; Colab GPU smoke test OK; không còn mâu thuẫn tài liệu; quyết định Run-all chốt.

### P1 — Hạ tầng GPU (Viên, 1–2 ngày)
- [ ] `src/gpu_timer.cuh`: lớp `StageTimer` bọc cudaEvent (pool event tái sử dụng, `begin(stage)`, `end(stage)`, `elapsed()`), `TransferTimer` cho H2D/D2H.
- [ ] Mở rộng `StageTimes` (thêm `h2d_ms`, `d2h_ms`, `kernel_total_ms`); cập nhật CSV/log, `midterm_workflow.py` → đổi tên thành `workflow.py` hoặc thêm `final_workflow.py` (giữ midterm chạy được để tham chiếu).
- [ ] Bật `--version 1|2|3` trong CLI + test CLI (từ chối version chưa hỗ trợ, in tên GPU).
- [ ] Thêm `--dump`, `verify_versions.py` (mục 2.3), thêm NVTX range quanh mỗi stage (`nvtxRangePush/Pop`, link `-lnvToolsExt` hoặc header-only NVTX3 **[XÁC NHẬN]**) để timeline Nsight Systems đọc được ngay.
- [ ] Cập nhật `Makefile` (target `stitch` bằng nvcc, `stitch_cpu` bằng g++).
- **DoD:** `./stitch ... --version 0` vẫn cho kết quả giống midterm; CSV mới parse được; `--dump` chạy trên V0; verify script so V0 với chính nó = PASS.

### P2 — V1: CUDA cơ bản, đủ 6 stage (≈ 4–6 ngày, song song theo người)
Ánh xạ thread theo bảng ở mục VIII.2 của notebook giữa kỳ; chi tiết triển khai & điểm dễ sai:

| Stage | Kernel (V1) | Lưu ý parity / hiệu năng |
|---|---|---|
| 1a | grayscale, 1 thread/pixel | Cùng công thức 0.299/0.587/0.114, cùng kiểu số học |
| 1b | Gauss ngang → dọc, global memory | Kernel từ `__constant__`; xử lý biên giống V0 (clamp/reflect) **[XÁC NHẬN]** |
| 2a | Sobel + tensor + Harris | Cùng thứ tự cộng; lưu response float |
| 2b | NMS 5×5 + ngưỡng → ghi ứng viên bằng `atomicAdd` | Thứ tự atomic **không xác định** → chỉ để gom; thứ tự cuối do bước sort quyết định |
| 2c | Top-K=2000 bằng sort khóa 64-bit | Khóa: `(sortable(response) << 32) \| (0xFFFFFFFF − idx)` với `idx = y*W + x`; sort **giảm dần** ⇒ response giảm, rồi y tăng, x tăng — khớp tie-break V0 (xem mục A.1). Có thể dùng `thrust::sort`/`cub::DeviceRadixSort` (V1 chấp nhận; **cite**). |
| 3 | BRIEF, 1 thread/keypoint | So sánh số nguyên → kỳ vọng khớp bit; xử lý keypoint sát biên giống V0 |
| 4a | Hamming top-2 + ratio, 1 thread/descriptor A, `__popcll` | Tie-break chọn **chỉ số nhỏ nhất** như V0 |
| 4b | Best-of-B cho cross-check | Cùng quy tắc tie-break |
| 5a | Sinh giả thuyết: 1 thread/hypothesis | **Mẫu 4 điểm phải giống V0**: sinh sẵn danh sách chỉ số mẫu bằng đúng RNG V0 trên host (2000×4 int, rất rẻ) rồi upload (xem A.2) |
| 5b | Đếm inlier: 1 block/hypothesis + reduction | Double trong DLT/chuẩn hóa như V0 |
| 5c | Chọn mô hình: argmax inlier, tie-break theo tổng bình phương sai số rồi chỉ số nhỏ nhất | **Phát lại logic dừng sớm của V0** trên mảng kết quả (A.2) |
| 5d | Tinh chỉnh trên inlier | Cộng dồn `AᵀA` bằng block-reduction; giải Jacobi 9×9 bằng 1 thread/1 block |
| 6 | Warp + blend, 1 thread/pixel canvas | Dùng `H⁻¹` tính trên host bằng code V0; bilinear + feather giống V0; ghi `uchar3` |

Việc theo người (đề xuất):
- **Tuấn:** S1–S3 + so khớp từng artefact (`gray`, `blur`, `keypoints`, `desc`) với V0.
- **Quốc:** S4–S5 + so `matches`, `H`, `inlier_mask`; viết test đơn vị GPU cho Hamming/DLT (dùng lại fixture của V0).
- **Viên:** S6, pipeline điều phối (cudaMalloc/H2D/D2H, canvas guard, 2 buffer ảnh), timing, CLI.
- Merge theo thứ tự: S1 → S2 → S3 → S4 → S5 → S6; sau **mỗi** stage chạy `verify_versions.py` trên artefact tương ứng (stage-by-stage "differential testing") thay vì debug cả pipeline khi sai.

- **DoD V1:** `--version 1` chạy 12 cấu hình không lỗi; verify PASS (Tier A hoặc B theo mục 4); synthetic translation/projective PASS với cùng ngưỡng 1 px; không rò bộ nhớ (`compute-sanitizer --tool memcheck` trên 1 cặp Small — **[XÁC NHẬN]** chạy được trên Colab).

### P3 — Đo V1 & xác định bottleneck (1–2 ngày) ← *điểm quyết định cho V2/V3*
- [ ] Chạy benchmark V1 (4 cặp × 3 cỡ × 5 lượt) + V0 cùng session; xuất bảng stage, transfer, end-to-end, speedup.
- [ ] **Nsight Systems** (bắt buộc): `nsys profile -o results/profiling/v1_<site>_<size> --stats=true --trace=cuda,nvtx,osrt ./stitch <A> <B> out.png --version 1 --runs 3` → lấy timeline: tỉ trọng kernel, khoảng trống giữa kernel (launch/sync), H2D/D2H, `cudaMalloc`.
- [ ] **Nsight Compute** cho 2 kernel tốn nhất: `ncu --set full -k regex:<kernel> -c 3 ...` hoặc ít nhất các metric: `dram__throughput.avg.pct_of_peak_sustained_elapsed`, `sm__warps_active.avg.pct_of_peak_sustained_active` (occupancy), `smsp__warp_issue_stalled_*`, `l1tex__t_sector_hit_rate`, `sm__throughput`. Lưu text vào `results/profiling/*.txt` và in vào notebook.
- [ ] Tính **p thực** của Amdahl cho V1 (phần chạy tuần tự = launch gap + cấp phát + transfer chưa overlap) và cập nhật phần Amdahl.
- [ ] Điền **bảng quyết định** (P4) bằng số thực.
- **DoD:** có file `docs/notes/v1-bottleneck.md` với: top-3 thành phần chiếm thời gian (kernel/transfer/malloc), số liệu Nsight, và 2 ý tưởng được chọn cho V2/V3 kèm lập luận.

### P4 — Chọn tối ưu theo số đo (cấm chọn trước)
Kế hoạch giữa kỳ dự kiến **V2 = shared-memory tile+halo cho Stage 1–2, V3 = 2 CUDA stream (A/B)**. Đó chỉ là *giả thuyết*. Trên GPU, S1–S2 có thể chỉ còn vài ms trong khi **H2D/D2H và cấp phát canvas 225 MB** (Large) có thể là phần lớn end-to-end — nếu đúng, ưu tiên khác. Dùng bảng sau; chọn **2 ý tưởng khác nhau, mỗi cái nhắm vào một bottleneck đã đo**:

| Nếu Nsight/stage timing cho thấy… | Ý tưởng ứng viên (1 ý tưởng chính / version) | Kỳ vọng & rủi ro cần kiểm chứng |
|---|---|---|
| Transfer + `cudaMalloc/Free` chiếm tỉ trọng cao nhất ở Large | **Pinned memory + buffer pool (cấp phát 1 lần ngoài vùng lặp)**; hoặc **giảm D2H** (chỉ trả vùng canvas thực sự có dữ liệu; ghi canvas dạng `uchar3` gọn) | Pinned thường nhanh hơn pageable rõ rệt; đo H2D/D2H băng thông thực so với PCIe |
| Gap giữa kernel và các stage S1–S3 của A/B tuần tự | **2 CUDA stream (A/B song song, overlap H2D của B với tính toán A)** | Chỉ hiệu quả nếu mỗi kernel chưa lấp đầy GPU; cần `cudaMallocHost`; kiểm tra bằng timeline nsys |
| S6 kernel dominant (băng thông ghi canvas) | **Tối ưu S6**: bỏ qua nhanh pixel ngoài footprint của B (bounding box + kiểm tra điều kiện sớm), vector hóa tải/ghi (`uchar4` pad), tile theo hàng để coalesce; *tùy chọn* texture bilinear | Texture filtering dùng trọng số cố định ~8-bit ⇒ **sai khác bit so với V0** → phải dùng tolerance (Tier B) và nói rõ |
| S1–S2 dominant | **Fuse + shared-memory tile + halo** (grayscale+blur; Sobel+Harris+NMS); **compaction bằng prefix-sum/warp-aggregated atomic** thay `atomicAdd` toàn cục; Top-K bằng CUB | Blur 5 tap khả tách có cường độ tính toán thấp ⇒ lợi ích có thể nhỏ; đo trước |
| S4 dominant (grid chỉ 2000 thread ⇒ chưa đủ lấp GPU) | **Tiling descriptor B vào shared memory + lưới 2D (tile A × tile B)** để tăng song song và tái sử dụng dữ liệu | Có thể cần reduction top-2 giữa các tile |
| S5 dominant (hiếm theo V0: 0.2%) | **1 warp/hypothesis**, FP32 nơi chất lượng cho phép | Rủi ro sai H; kiểm bằng synthetic |
| Không stage nào vượt trội, launch overhead lớn | **Kernel fusion** hoặc **CUDA Graphs** | Graph khó debug; chỉ dùng khi timeline cho thấy gap rõ |

Mỗi version tối ưu trong notebook phải có đủ 5 phần (đề 5.2): **a. Bottleneck (kèm nsys/ncu) · b. Idea · c. Implementation (đoạn code chính) · d. Result (verify + timing + speedup vs V0 và vs trước) · e. Analysis (khớp kỳ vọng không, vì sao).**

### P5 — V2 (1 ý tưởng; 3–5 ngày)
- [ ] Mở nhánh `feat/v2-<ý-tưởng>`; chỉ thay đổi liên quan 1 ý tưởng; giữ tham số y hệt.
- [ ] Verify (mục 4) + synthetic; benchmark cùng session; profile **trước/sau** cho kernel/stage mục tiêu (chứng minh bottleneck dịch chuyển hay không).
- [ ] Ghi tóm tắt vào `docs/notes/v2.md` (a–e). Nếu speedup < kỳ vọng hoặc chậm hơn → phân tích nguyên nhân thật (occupancy, bank conflict, register spill, divergence…), **không giấu**.
- **DoD:** V2 verify PASS; có ảnh/text profiling "trước–sau"; bảng speedup vs V0 và vs V1.

### P6 — V3 (1 ý tưởng khác; 3–5 ngày)
- Lặp quy trình P5 trên nền V2. **Phải re-profile V2** để chọn ý tưởng V3 (bottleneck đã dịch chuyển).
- *(Tùy chọn V4 nếu còn thời gian và còn bottleneck đo được. Không bắt buộc; không làm V4 nếu đe dọa tiến độ báo cáo.)*

### P7 — Benchmark cuối cùng (Viên, 1 ngày, **sau code freeze**)
- [ ] Trên **một session Colab GPU mới**: chạy V0..Vn × 4 cặp × 3 cỡ × (1 warm-up + ≥5 lượt) trong một workflow duy nhất; lưu `results/final/timing_all.csv`, `environment.json` (có tên GPU), `verify_all.json`.
- [ ] Sinh bảng: (i) stage-by-stage mỗi version; (ii) kernel total / transfer / end-to-end; (iii) speedup vs V0 và vs trước cho từng cỡ và từng cặp; (iv) breakdown theo stage của **version tốt nhất**; (v) biểu đồ: bar speedup, stacked time, scaling theo pixel/canvas; (vi) so sánh Amdahl dự đoán vs thực đo.
- [ ] Ghi min bên cạnh mean khi CV > 10%.
- [ ] Nếu Colab cấp GPU khác giữa các lần → chạy lại toàn bộ trong 1 session; không trộn số từ session khác.

### P8 — Notebook cuối (mỗi người viết phần của mình, Viên tổng hợp)
Cấu trúc **bắt buộc** (đề 5.2) — map từ notebook giữa kỳ:

| Mục đề | Nội dung | Nguồn tái dùng |
|---|---|---|
| 1. Team information | Tên, MSSV, bảng đóng góp **theo stage và theo version** | Mục II midterm + mở rộng V1–V3 |
| 2. Introduction | Bài toán, pipeline (viết bằng lời nhóm) | Mục III |
| 3. Chosen methods | Phương pháp từng stage + lý do chất lượng/song song + tham số | Mục IV |
| 4. V0 Sequential | Thiết kế, code, panorama, timing, hot stage | Mục V–VI (rút gọn, số **đo lại cùng session**) |
| 5. V1 Basic CUDA | Ánh xạ thread/block, code, verify, timing, speedup | Mục VIII.2 + mới |
| 6. V2, V3… | 5 phần a–e mỗi version | Mới |
| 7. Final comparison | Bảng speedup, biểu đồ, breakdown best version | Mới |
| 8. Results gallery | Panorama 4 cặp (+ ảnh đề cho nếu có) + ≥1 failure case có giải thích | Gallery midterm, `challenge` |
| 9. Conclusion | Bài học, hạn chế, hướng tiếp theo | Mới |
| 10. References | Tài liệu + code đã tham khảo (CUB/Thrust/NVIDIA docs…) + **khai báo AI** | Mục IX, cập nhật |

Yêu cầu kỹ thuật của notebook:
- [ ] Cell đầu: kiểm tra GPU (`nvidia-smi`), cài/clone repo, tải dataset (P0.4), build bằng nvcc, chạy test; **fail rõ ràng nếu không có GPU**.
- [ ] Phần dùng Nsight: cell chạy `nsys`/`ncu` có `try/except`; nếu không chạy được trên session thì **đọc file profiling đã lưu trong repo** và ghi rõ nguồn.
- [ ] Số trong text sinh từ DataFrame (R1). Tránh viết "nhanh gấp X" bằng tay.
- [ ] Chạy **Run all** trên Colab mới → kiểm tra không exception, output đã lưu, tải `.ipynb` với output → xuất PDF (ví dụ `jupyter nbconvert --to pdf` hoặc in từ trình duyệt; kiểm tra ảnh không bị cắt).
- [ ] Link video YouTube + link GitHub (repo phải xem được khi chấm).
- Giữ mức "trung thực" như midterm: phân biệt *quan sát* và *nguyên nhân giả thuyết*, không kết luận thừa.

### P9 — Gallery & failure analysis
- [ ] Gallery cuối: 4 cặp × 3 cỡ với panorama của **version tốt nhất** (và 1 ảnh đối chiếu V0 để chứng minh khớp).
- [ ] Failure case: dùng `challenge` Large (inlier 32/78 = 41.0%, độ phủ ngang 27.8%). Bổ sung thí nghiệm kiểm chứng giả thuyết (parallax / cấu trúc lặp / lá cây): ví dụ chạy cylindrical, vẽ phân bố inlier, thử ratio/threshold; nêu rõ cái gì *đã chứng minh* và cái gì *vẫn là giả thuyết*.
- [ ] (Nếu đề/giảng viên có ảnh mẫu) thêm 1–2 cặp ảnh đó vào gallery theo mục 5.2.8 ("provided and the team's own pairs") **[XÁC NHẬN với đề/giảng viên]**.
- [ ] Ghi chú: nên có **ảnh quan sát lỗi** (đường nối, vùng đen, giãn phối cảnh) crop phóng to kèm mô tả.

### P10 — README, slides, video, đóng gói
- [ ] **README.md** theo đề: cài đặt (dependencies, **CUDA version**, thư viện), lệnh biên dịch (nvcc + fallback g++), ví dụ chạy từng version, **phần cứng** (model GPU + VRAM; chạy thử trên Colab T4 hay GPU khác — ghi đúng từ output `nvidia-smi`), **output kỳ vọng** (mẫu log + CSV + ảnh), **link video**, cấu trúc thư mục cập nhật. Xóa/cập nhật câu "V1–V3 chưa triển khai".
- [ ] **Slides** (≈ 15–20 trang): vấn đề → pipeline → phương pháp → V0 → V1 → V2 → V3 → so sánh → gallery/failure → bài học.
- [ ] **Video 20–30 phút** (đề chia sẵn): Tổng quan + hướng tiếp cận **4–6'**; Demo chạy code thật **6–9'**; Kết quả hiệu năng & phân tích **6–9'**; Tối ưu chính + bài học **4–6'**. Upload YouTube **Unlisted**, **không** upload Moodle; dán link vào notebook + README. Quay thử demo trước (Colab chậm/hết phiên là rủi ro).
- [ ] **Gói nộp**: source (.cpp/.cu/.h), `README.md`, notebook `.ipynb` (có output) + PDF, slides; kiểm tra build từ ZIP sạch.
- [ ] **Luyện vấn đáp** (mục 7).

---

## 4. TIÊU CHÍ NHẤT QUÁN VỚI V0 (CONSISTENCY)

Đề yêu cầu "mọi version cho kết quả nhất quán với V0". Đề xuất tiêu chí **do nhóm chọn** (ghi rõ trong notebook, giống cách nhóm đã chọn ngưỡng 1 px ở synthetic):

| Mức | Dùng cho | Artefact | Tiêu chí |
|---|---|---|---|
| **Tier A – khớp bit/gần bit** (mục tiêu V1) | V1; V2/V3 nếu ý tưởng không đổi số học | `gray`, `blur` | sai lệch tuyệt đối tối đa ≤ 1 mức xám |
| | | `keypoints` | **trùng 100%** tập (x,y) sau Top-K (hoặc ≥ 99.5% nếu có sai khác do làm tròn float, *nêu rõ nguyên nhân*) |
| | | `descriptors` | trùng 100% bit với các keypoint chung |
| | | `matches` | trùng 100% cặp (hoặc ≥ 98%) |
| | | `H` | sai khác 4 góc ảnh B ≤ 0.01 px |
| | | `panorama` | ≥ 99.9% pixel có \|Δ\| ≤ 1; PSNR ≥ 55 dB |
| **Tier B – tolerance có chủ đích** | Tối ưu đổi số học (texture bilinear, fast-math, FP32 thay FP64, reduced precision) | `keypoints` | Jaccard ≥ 0.98 |
| | | `H` | sai khác 4 góc ≤ 0.5 px (so với V0) và synthetic vẫn PASS (≤ 1 px) |
| | | `panorama` | PSNR ≥ 45 dB; mean \|Δ\| ≤ 0.5/255; không có vùng sai cục bộ lớn (kiểm tra bản đồ sai lệch) |

Quy tắc: nếu một version rơi vào Tier B, **ghi rõ vì sao** (ý tưởng nào làm đổi số học) và xác nhận chất lượng panorama bằng mắt + số. Verify chạy trên **cả 12 cấu hình**, không chỉ 1 ảnh. Thêm vào test: synthetic translation + projective cho mọi version.

---

## 5. RỦI RO & PHƯƠNG ÁN DỰ PHÒNG

| Rủi ro | Dấu hiệu | Dự phòng |
|---|---|---|
| Keypoint GPU lệch V0 (float/atomic/tie) | Jaccard < 1 ở bước verify Stage 2 | Kiểm `--fmad=false`; cố định khóa sort; so `harris.bin` để khoanh vùng pixel lệch; nếu lệch do hằng số float ngưỡng → thống nhất cách tính trên host |
| RANSAC cho H khác V0 | `H` lệch, inlier khác | Dùng mẫu sinh từ RNG V0 + phát lại logic dừng sớm (A.2); nếu vẫn lệch, ghi rõ và dùng Tier B với synthetic làm chứng cứ chất lượng |
| Hết VRAM ở canvas lớn (sky Large ≈ 225 MB + buffer) | `cudaMalloc` fail | Guard + thông báo; tái sử dụng buffer; ghi canvas theo chunk (ý tưởng riêng, có thể là V2/V3) |
| `ncu` không chạy trên Colab (lỗi quyền counter) | `ERR_NVGPUCTRPERM`/không có metric | Dùng **nsys** (timeline + `--stats`), event timing từng kernel, tính băng thông hiệu dụng = byte/ms so với đỉnh GPU, và ghi rõ giới hạn; thử `ncu` trên máy local có GPU rồi nhúng text kết quả |
| Colab ngắt phiên/GPU khác nhau giữa các lần | Số liệu không so sánh được | Chạy toàn bộ benchmark trong 1 session, lưu CSV + environment ngay; không ghép số từ session khác |
| Timing nhiễu (V0 CV tới 25%) | std lớn | Tăng `--runs` (10), báo mean/min/std; chạy V0 ngay cạnh GPU versions cùng session |
| Speedup S6 bị chặn bởi D2H | Kernel S6 vài ms nhưng end-to-end vẫn lớn | Báo cả "kernel-only speedup" và "end-to-end speedup"; đây là phân tích có giá trị, không phải thất bại |
| Tối ưu không cải thiện/chậm hơn | Speedup ≤ 1 | Vẫn nộp, phân tích trung thực (R6), nhưng thử thêm 1 ý tưởng khác nếu còn thời gian |
| Chia công việc lệch, 1 người không giải thích được code | Vấn đáp yếu | Mỗi người **phải** giải thích 1 stage của người khác (mục 7); agent sinh `docs/notes/<stage>-explained.md` |
| Repo private, Drive link không mở được | Run-all lỗi trên máy chấm | Test bằng tài khoản không thuộc nhóm trước deadline (P0.4) |

---

## 6. CHECKLIST ĐỐI CHIẾU ĐỀ BÀI (tick trước khi nộp)

**Phiên bản & code**
- [ ] V0 đơn luồng CPU, `std::chrono::high_resolution_clock`
- [ ] V1: mọi stage chạy trên GPU, kernel đơn giản, global memory
- [ ] ≥ 2 bản tối ưu, mỗi bản 1 ý tưởng chính, kế thừa version trước
- [ ] Một chương trình `./stitch <left> <right> <out> --version <N> [--runs N]` (mặc định runs = 5)
- [ ] Mọi version khớp V0 (mục 4) — có bảng verify trong notebook

**Đo lường**
- [ ] CUDA events quanh từng stage; warm-up; ≥ 5 lượt; báo mean (+ min nếu nhiễu)
- [ ] Báo: per-stage, total kernel, H2D/D2H, end-to-end; loại I/O đĩa
- [ ] Speedup vs V0 **và** vs version trước, **mọi cỡ**
- [ ] Cùng GPU, cùng session, **in tên GPU** với mọi kết quả
- [ ] Profiling Nsight (nsys timeline / ncu metrics) cho **mỗi** bản tối ưu

**Notebook**
- [ ] Đủ 10 mục theo đề, có bảng đóng góp theo stage **và** version
- [ ] Run all trên Colab GPU mới, chỉ upload dataset (nếu cần)
- [ ] Output cell đã lưu; mọi số trong text từ output cell
- [ ] Gallery có ảnh nhóm + ≥ 1 failure case giải thích
- [ ] References + khai báo AI đúng công cụ/mục đích
- [ ] Xuất PDF

**Nộp bài**
- [ ] README đủ 5 mục (setup, compile, run, hardware, expected output) + link video
- [ ] Slides
- [ ] Video 20–30 phút, YouTube Unlisted, link trong notebook + README, **không** upload Moodle
- [ ] Trích dẫn code ngoài tại chỗ dùng

---

## 7. CHUẨN BỊ VẤN ĐÁP (mỗi người phải trả lời được)

1. Vì sao Stage 6 chiếm ~62% ở V0 và nó phụ thuộc vào đại lượng nào (canvas, không phải input)? Trên GPU nó bị giới hạn bởi gì?
2. Vì sao Top-K trên GPU cần khóa tie-break; atomic compaction làm gì với thứ tự; làm sao đảm bảo kết quả xác định?
3. `__popcll` và Hamming top-2: vì sao 1 thread/descriptor A chỉ cho 2000 thread và cách tiling cải thiện; ratio test + cross-check làm gì?
4. RANSAC song song: mỗi hypothesis độc lập; vì sao GPU và CPU có thể chọn khác nhau nếu CPU dừng sớm; bạn đã xử lý ra sao?
5. Vì sao Gauss khả tách giảm k² → 2k; shared-memory tile + halo giảm global read thế nào; khi nào lợi ích nhỏ?
6. Vì sao `--fmad=false` ở V1; texture bilinear vì sao làm lệch bit so với V0?
7. Occupancy, coalescing, bank conflict, warp divergence: kernel nào của nhóm bị ảnh hưởng, bằng chứng ncu?
8. Pinned memory / streams hoạt động ra sao; vì sao overlap có thể không giúp nếu kernel đã lấp đầy GPU?
9. Amdahl dự đoán vs thực đo: sai lệch từ đâu (transfer, launch gap, malloc)?
10. Vì sao `challenge` thất bại (đã chứng minh gì, còn là giả thuyết gì)? Homography giả định điều gì?
11. Phần nào do AI hỗ trợ và bạn **sửa/giải thích** được ra sao?

---

## PHỤ LỤC A — GỢI Ý KỸ THUẬT (agent phải đối chiếu với code V0 trước khi dùng)

### A.1 Khóa Top-K xác định
```cpp
// resp: float response (>0 sau ngưỡng); idx = y * width + x (row-major)
__device__ inline uint32_t sortable(float f) {          // float -> uint32 giữ thứ tự
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ inline uint64_t topk_key(float resp, uint32_t idx) {
    // Sắp xếp GIẢM DẦN theo key: response lớn trước; cùng response thì idx nhỏ trước
    return (uint64_t(sortable(resp)) << 32) | uint64_t(0xFFFFFFFFu - idx);
}
```
Kiểm tra với `param`/test V0: tie-break của V0 là *response giảm, y tăng, x tăng* ⇒ tương đương `idx` tăng khi cùng response. **[XÁC NHẬN]** với `v0_stage1_3.cpp`.

### A.2 RANSAC: song song hóa mà vẫn khớp V0
1. Trên host, dùng **đúng RNG/seed của V0** sinh `samples[2000][4]` (chỉ số match) và upload.
2. GPU: mỗi hypothesis (1 thread/warp/block) giải DLT, tính số inlier + tổng bình phương sai số → mảng `(inliers[i], err[i], ok[i])`.
3. Host (hoặc 1 thread GPU): **phát lại** vòng lặp tuần tự của V0 trên mảng kết quả: cập nhật best theo luật của V0, cập nhật số vòng yêu cầu theo công thức confidence 0.99, dừng đúng ở vòng mà V0 dừng. Như vậy GPU tính hết các hypothesis (song song, rẻ), nhưng kết quả chọn **y hệt** V0.
4. Tinh chỉnh trên inlier theo đúng quy trình V0.
*(Stage 5 chỉ ~0.2% thời gian V0 — ưu tiên đúng hơn nhanh.)*

### A.3 Khung timing GPU
```cpp
struct StageTimer {
    cudaEvent_t b[8], e[8];
    void begin(int s, cudaStream_t st=0){ cudaEventRecord(b[s], st); }
    void end(int s, cudaStream_t st=0){ cudaEventRecord(e[s], st); }
    float ms(int s){ cudaEventSynchronize(e[s]); float t; cudaEventElapsedTime(&t,b[s],e[s]); return t; }
};
// total_ms: cudaDeviceSynchronize(); t0=chrono::now(); ...pipeline...; cudaDeviceSynchronize(); t1=chrono::now();
```
Khi dùng nhiều stream (V3 nếu chọn): đo mỗi stage bằng event **trên đúng stream của nó**, còn `total_ms` bằng chrono + sync toàn cục; nêu rõ trong notebook rằng tổng stage > end-to-end khi có overlap.

### A.4 Lệnh profiling mẫu
```bash
mkdir -p results/profiling
# Timeline
nsys profile -o results/profiling/v1_bedroom_1920 --force-overwrite true --stats=true \
     --trace=cuda,nvtx,osrt ./stitch data/benchmark/bedroom_left_1920.jpg \
     data/benchmark/bedroom_right_1920.jpg /tmp/out.png --version 1 --runs 3
# Kernel metrics (2 kernel tốn nhất, 3 lần launch)
ncu --set full -k regex:"warp|harris|hamming" -c 3 \
    -o results/profiling/v1_kernels ./stitch ... --version 1 --runs 1
ncu --import results/profiling/v1_kernels.ncu-rep --page details > results/profiling/v1_kernels.txt
```
Lưu **bản text/ảnh chụp** vào repo để notebook hiển thị được kể cả khi `ncu` không chạy trên session chấm.

### A.5 Cấu trúc thư mục bổ sung đề xuất
```
src/
  v1_stage1_3.cu  v1_stage4_5.cu  v1_stage6.cu  v1_pipeline.cu
  v2_*.cu  v3_*.cu            # chỉ file thay đổi; còn lại tái dùng từ version trước
  gpu_timer.cuh  verify_dump.cpp
  scripts/ final_workflow.py  verify_versions.py  run_all_versions.py
docs/notes/  decisions.md  v0-contract.md  v1-bottleneck.md  v2.md  v3.md
results/
  final/ timing_all.csv  environment.json  verify_all.json
  profiling/ *.nsys-rep|*.txt|*.png
```

---