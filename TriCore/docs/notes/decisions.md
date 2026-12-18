# NHẬT KÝ QUYẾT ĐỊNH THIẾT KẾ (DESIGN DECISIONS) - CSC14120 NHÓM 17

> Tài liệu ghi nhận các quyết định kỹ thuật quan trọng của nhóm trong quá trình chuyển dịch từ V0 (CPU tuần tự) sang V1, V2, V3 (CUDA tối ưu hóa). Mọi quyết định đều có ngày tháng, người đề xuất/thực hiện, lý do kỹ thuật và đối chiếu với quy tắc của môn học.

---

## 1. Danh sách quyết định

### QĐ-01 (17/11/2026): Ban hành Hợp đồng bất biến V0 (`docs/notes/v0-contract.md`)
- **Bối cảnh:** Nhóm cần triển khai V1 (CUDA cơ bản) và đảm bảo tính nhất quán (parity) theo tiêu chuẩn Tier A với V0 CPU. Bất kỳ sai lệch nào về quy ước số học (thứ tự cộng, làm tròn, tie-break) đều khiến V1 không thể pass bài kiểm tra hồi quy.
- **Quyết định:**
  - Khóa toàn bộ định dạng buffer: ảnh xám và ảnh mờ lưu `uint8_t` (giá trị $[0, 255]$), intermediate tensor lưu `float`.
  - Giữ nguyên công thức Sobel và thứ tự cộng của V0 CPU.
  - Khóa quy tắc Tie-break Top-K Harris: ưu tiên `response` giảm dần $\to$ `y` tăng dần $\to$ `x` tăng dần. Trên GPU sẽ dùng khóa 64-bit `(sortable(response) << 32) | (0xFFFFFFFF - idx)`.
  - Khóa quy tắc Hamming: khi hai đặc trưng cùng khoảng cách, ưu tiên chỉ số nhỏ hơn xuất hiện trước.
  - BRIEF offsets: Khởi tạo trên Host bằng seed LCG `0x13579BDFu` cố định rồi nạp lên `__constant__` trên GPU.
  - Build V1 với `--fmad=false` để ngăn trình biên dịch nvcc tự động gộp lệnh FMA làm lệch bit so với CPU x86-64.
- **Tác động:** Đảm bảo V1 đạt Tier A/Tier B parity với V0 mà không thay đổi bất kỳ tham số thuật toán nào.

---

### QĐ-02 (19/11/2026): Hoàn thiện song song hóa GPU cho toàn bộ 6 giai đoạn (bao gồm Stage 5 RANSAC GPU và Stage 6 Cylindrical GPU)
- **Bối cảnh:** Mục 3 của đề bài (`Final_Project_Requirements.md`) yêu cầu V1 phải chạy mọi giai đoạn trên GPU ("Every stage runs on the GPU with straightforward kernels"). Trong phiên bản ban đầu, Stage 5 (RANSAC) vẫn gọi hàm CPU `estimate_homography_ransac`, và Stage 6 trên GPU chưa hỗ trợ chế độ chiếu mặt trụ (`--projection cylindrical`) cũng như giới hạn an toàn canvas (`kMaxCanvasScale`).
- **Quyết định:**
  - Triển khai kernel `ransac_hypotheses_kernel` trong `src/cuda_kernels.cuh`: mỗi thread GPU độc lập giải một giả thuyết 4-Point Normalized DLT bằng phép quay Jacobi $9 \times 9$ ở độ chính xác `double` và đếm số lượng inliers trên toàn bộ tập matches, sau đó phát lại đúng quy tắc dừng sớm thích ứng (confidence 0.99) của V0 từ seed cố định `0x54524943u`.
  - Bổ sung hàm `compute_canvas_geometry` và cập nhật `warp_and_blend_kernel` trên GPU hỗ trợ đầy đủ cả hai chế độ `planar` và `cylindrical` kèm kiểm tra an toàn tràn bộ nhớ canvas giống hệt V0.
- **Tác động:** Toàn bộ 6 giai đoạn thực thi hoàn toàn trên GPU ở V1, V2, V3 và vẫn duy trì Tier A Parity 100% so với V0.

### QĐ-03 (19/11/2026): Nâng cấp V2 với Shared Memory Descriptor Tiling (Stage 4) và V3 với Pinned Memory Pool + Event Synchronization
- **Bối cảnh:**
  - Ở V2, ngoài lọc không gian Gauss (Stage 1) và Sobel (Stage 2) có hệ số đọc lặp lân cận $5\times - 9\times$, giai đoạn so khớp vét cạn All-Pairs Hamming (Stage 4) cũng đọc lặp lại toàn bộ mảng descriptors ảnh B cho mỗi descriptor ảnh A.
  - Ở V3, việc gọi `cudaStreamSynchronize` tuần tự từng giai đoạn và cấp phát/giải phóng `cudaHostAlloc` liên tục trong mỗi lượt đo tạo ra chi phí hệ thống (OS page-locking syscall overhead) ở độ phân giải 4K.
- **Quyết định:**
  - Tại V2 (`match_hamming_tiled_kernel` & `match_reverse_best_tiled_kernel`): Chia mảng descriptors thành các khối `MATCH_TILE_SIZE = 256` nạp vào `__shared__ Descriptor`, giúp giảm 256 lần số yêu cầu đọc Global Memory ở Stage 4, và cho V3 kế thừa toàn bộ kernel Tiled này của V2.
  - Tại V3 (`src/v3_pipeline.cu`): Sử dụng `PinnedHostCache` để tái sử dụng vùng nhớ khóa trang giữa các lần chạy và đồng bộ hóa hai luồng `streamA`, `streamB` bằng `cudaEventRecord` + `cudaStreamWaitEvent` để đo chính xác thời gian gối đầu của hai nhánh xử lý ảnh A và B.

---
