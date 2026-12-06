# HỢP ĐỒNG BẤT BIẾN V0 (V0 CONTRACT) - CSC14120 NHÓM 17

> **Tài liệu chuẩn mực kỹ thuật (Ground Truth)** dành cho quá trình triển khai các phiên bản tăng tốc GPU (V1, V2, V3).  
> **Quy tắc bất biến:** Mọi kernel CUDA và cấu trúc dữ liệu trên GPU phải tuân thủ nghiêm ngặt các kiểu dữ liệu, công thức toán học, quy ước làm tròn và luật phá vỡ thế hòa (tie-break) được ghi nhận tại tài liệu này. Bất kỳ sự sai lệch nào cũng dẫn đến vi phạm Tier A/Tier B parity (FINAL_PROJECT_PLAN.md Mục 4).

---

## 1. TỔNG QUAN PIPELINE VÀ DÒNG CHẢY DỮ LIỆU

```text
[Ảnh A (RGB8)] ----------> [to_gray] -> [gaussian_blur] -> [detect_keypoints] -> [compute_descriptors]
                                                                                       |
[Ảnh B (RGB8)] ----------> [to_gray] -> [gaussian_blur] -> [detect_keypoints] -> [compute_descriptors]
                                                                                       |
                                                                                       v
[Ảnh Panorama] <--------- [warp_and_blend] <--------- [estimate_homography_ransac] <-- [match_descriptors]
```

### Bộ đệm trung gian & Kiểu dữ liệu tương ứng:
| Giai đoạn | Tên Buffer | Kiểu dữ liệu C++ | Kích thước | Ghi chú bố cục bộ nhớ |
|---|---|---|---|---|
| Input | `A`, `B` | `uint8_t` | $W \times H \times 3$ | Liên tục, Row-major, RGB |
| S1a | `grayA`, `grayB` | `uint8_t` | $W \times H \times 1$ | Liên tục, Row-major, 1 kênh |
| S1b | `blurA`, `blurB` | `uint8_t` | $W \times H \times 1$ | Liên tục, Row-major, 1 kênh |
| S2 | `sxx`, `syy`, `sxy`, `response` | `float` | $W \times H \times 1$ | 4 buffer phụ nội bộ Stage 2 |
| S2 | `kptsA`, `kptsB` | `struct Keypoint` | Tối đa $K=2000$ | `{float x, y, response, angle}` (16 byte) |
| S3 | `descA`, `descB` | `struct Descriptor`| $K \times 32$ byte | `union { uint64_t words[4]; uint8_t bytes[32]; }` |
| S4 | `matches` | `struct Match` | Biến thiên | `{int idxA, idxB, float distance}` (12 byte) |
| S5 | `H` | `struct Homography` | 9 phần tử | `double h[9]` (Row-major 3x3) |
| S5 | `inliers` | `int` | Danh sách chỉ số | Chỉ số trỏ vào mảng `matches` |
| S6 | `out` | `uint8_t` | $W_{canvas} \times H_{canvas} \times 3$ | Liên tục, Row-major, RGB (pixel ngoài để 0) |

---

## 2. CHI TIẾT TỪNG GIAI ĐOẠN (SPECIFICATION BY STAGE)

### 2.1 Stage 1a - Chuyển mức xám (`to_gray`)
- **Tập tin nguồn:** `src/v0_stage1_3.cpp` (`to_gray`)
- **Công thức:** Chuẩn ITU-R BT.601
  $$\text{gray} = \text{clamp\_u8}(0.299 \cdot R + 0.587 \cdot G + 0.114 \cdot B)$$
  với $R, G, B \in [0, 255]$ ép kiểu sang `float`.
- **Thứ tự số học:** Phép nhân $0.299 \cdot R$, sau đó cộng $0.587 \cdot G$, rồi cộng $0.114 \cdot B$.
- **Làm tròn & Kẹp biên (`clamp_u8`):**
  - Kẹp khoảng: `std::max(0.0f, std::min(255.0f, value))`.
  - Làm tròn: `std::lround(value)` (làm tròn số bán nguyên ra xa gốc tọa độ 0: $0.5 \to 1$).
  - Ép kiểu: `static_cast<uint8_t>`.

---

### 2.2 Stage 1b - Làm mờ Gauss khả tách (`gaussian_blur`)
- **Tập tin nguồn:** `src/v0_stage1_3.cpp` (`gaussian_blur`)
- **Tham số mặc định:** $\sigma = 1.0$, $\text{radius} = 2$ (kích thước lọc $2 \times \text{radius} + 1 = 5$).
- **Trọng số Gauss 1D (tính trên CPU):**
  $$\text{weight}(i) = \exp\left(-\frac{i^2}{2\sigma^2}\right), \quad i \in [-2, 2]$$
  Chuẩn hóa: $\text{kernel}[i + \text{radius}] = \frac{\text{weight}(i)}{\sum_{j=-2}^2 \text{weight}(j)}$.
- **Xử lý biên ảnh:** `clamp_index(v, 0, limit - 1)` (Replicate/Clamp border).
- **Thực thi 2 lượt tách biệt:**
  1. **Lượt ngang (Horizontal pass):**
     $$\text{horizontal}[y \cdot W + x] = \sum_{k=-2}^{2} \text{kernel}[k+2] \cdot \text{gray}( \text{clamp}(x+k, 0, W-1), y )$$
     *Buffer trung gian:* Mảng `float` kích thước $W \times H$.
  2. **Lượt dọc (Vertical pass):**
     $$\text{sum} = \sum_{k=-2}^{2} \text{kernel}[k+2] \cdot \text{horizontal}[ \text{clamp}(y+k, 0, H-1) \cdot W + x ]$$
     $$\text{out\_blur}(x, y) = \text{clamp\_u8}(\text{sum})$$
- **Lưu ý GPU:** Kernel Gauss tính 1 lần trên Host, chép lên `__constant__`. Không làm tròn trung gian sau lượt 1.

---

### 2.3 Stage 2 - Phát hiện điểm đặc trưng (`detect_keypoints`)
- **Tập tin nguồn:** `src/v0_stage1_3.cpp` (`detect_keypoints`)
- **Tham số:** $K = 2000$, $\kappa = 0.04$, $\text{corner\_thresh} = 10^{-4}$, $\text{NMS window} = 5$ (radius = 2), $\text{patch\_size} = 31$.

#### Bước 2a: Đạo hàm Sobel 3×3 & Ma trận cấu trúc
- Miền tính: $y \in [1, H - 2]$, $x \in [1, W - 2]$. Các pixel sát biên ảnh gán $0.0f$.
- Toán tử Sobel (đúng thứ tự phép cộng/trừ trong V0):
  $$G_x = -I(x-1, y-1) + I(x+1, y-1) - 2I(x-1, y) + 2I(x+1, y) - I(x-1, y+1) + I(x+1, y+1)$$
  $$G_y = -I(x-1, y-1) - 2I(x, y-1) - I(x+1, y-1) + I(x-1, y+1) + 2I(x, y+1) + I(x+1, y+1)$$
- Phần tử tensor bậc hai: $S_{xx} = G_x^2, \; S_{yy} = G_y^2, \; S_{xy} = G_x G_y$.

#### Bước 2b: Làm mượt Tensor bằng bộ lọc tách được $[0.25, 0.5, 0.25]$
- Áp dụng độc lập cho $S_{xx}, S_{yy}, S_{xy}$.
- Xử lý biên: `clamp_index(idx, 0, limit - 1)`.
- Hai lượt ngang rồi dọc, tích chập với trọng số $[0.25, 0.5, 0.25]$.

#### Bước 2c: Phản hồi góc Harris & Ngưỡng động
- Miền tính: $y \in [1, H - 2]$, $x \in [1, W - 2]$.
  $$\det = S_{xx} S_{yy} - S_{xy}^2, \quad \text{trace} = S_{xx} + S_{yy}$$
  $$R(x, y) = \det - \kappa \cdot \text{trace}^2$$
- Tìm giá trị lớn nhất: $R_{\max} = \max_{x,y} R(x, y)$. Nếu $R_{\max} \le 0$, trả về danh sách rỗng.
- Ngưỡng lọc: $\text{threshold} = \max(\text{corner\_thresh}, R_{\max} \cdot \text{corner\_thresh})$.

#### Bước 2d: Khử cực đại cục bộ (NMS 5×5)
- Lề an toàn biên: $\text{margin} = \max(1 + \text{nms\_radius}, \lfloor \text{patch\_size} / 2 \rfloor) = \max(1 + 2, 15) = 15$.
- Miền quét: $y \in [15, H - 16]$, $x \in [15, W - 16]$.
- Điều kiện trở thành ứng viên:
  1. $R(x, y) > \text{threshold}$ (so sánh **lớn hơn nghiêm ngặt** `>`).
  2. Với mọi lân cận $(dx, dy) \in [-2, 2]^2 \setminus \{(0,0)\}$:
     $$\text{Nếu } R(x+dx, y+dy) > R(x, y) \implies \text{loại bỏ (break)}$$
     *(Lưu ý: Nếu bằng nhau $R_{nbr} == R_{curr}$, không bị loại bỏ ở vòng NMS, mà giải quyết bằng tie-break ở bước sort).*

#### Bước 2e: Top-K và Quy ước Tie-break (BẮT BUỘC)
- Sắp xếp danh sách ứng viên theo thứ tự ưu tiên:
  1. `response` **giảm dần** (`a.response > b.response`).
  2. `y` **tăng dần** (`a.y < b.y`).
  3. `x` **tăng dần** (`a.x < b.x`).
- Chọn tối đa $\min(\text{candidates.size()}, 2000)$ phần tử đầu tiên.
- **Quy tắc ánh xạ sang khóa GPU 64-bit (sortable uint64):**
  $$\text{key} = (\text{sortable\_float32}(R) \ll 32) \mid (0\text{xFFFFFFFF} - (y \cdot W + x))$$
  Sắp xếp giảm dần trên key 64-bit này sẽ bảo toàn $100\%$ tính thứ tự giống hệt V0 CPU.

---

### 2.4 Stage 3 - Trích xuất vector mô tả BRIEF-256 (`compute_descriptors`)
- **Tập tin nguồn:** `src/v0_stage1_3.cpp` (`compute_descriptors`, `make_brief_pattern`)
- **Cấu trúc Descriptor:** 256 bit $= 32$ byte $= 4 \times \text{uint64}$.
- **Bộ sinh mẫu ngẫu nhiên (LCG cố định):**
  - $\text{radius} = \lfloor \text{patch\_size} / 2 \rfloor = 15$. $\text{span} = 2 \cdot \text{radius} + 1 = 31$.
  - Trạng thái ban đầu: `uint32_t state = 0x13579BDFu`.
  - Công thức LCG Numerical Recipes:
    $$\text{state} = \text{state} \cdot 1664525\text{u} + 1013904223\text{u}$$
    $$\text{offset} = (\text{state} \pmod{\text{span}}) - \text{radius}$$
  - Sinh 512 giá trị offset cho 256 cặp kiểm tra $(p_1, p_2)$ với $p = (\Delta x, \Delta y)$.
  - Bảng mẫu được khởi tạo trên CPU và đưa vào `__constant__` trên GPU.
- **Tính từng bit:**
  - Tâm điểm: $c_x = \text{lround}(kpt.x)$, $c_y = \text{lround}(kpt.y)$.
  - Tọa độ mẫu: $(x_1, y_1) = (\text{clamp}(c_x + \Delta x_1, 0, W-1), \text{clamp}(c_y + \Delta y_1, 0, H-1))$.
  - So sánh:
    $$\text{Nếu } I(x_1, y_1) < I(x_2, y_2) \implies \text{bit thứ } b = 1, \text{ ngược lại } 0$$
    (So sánh **nhỏ hơn nghiêm ngặt** `<` trên mức xám `uint8_t` của ảnh sau làm mờ `blur`).
  - Ghi bit: `words[b / 64] |= (1ULL << (b % 64))`.

---

### 2.5 Stage 4 - So khớp đặc trưng (`match_descriptors`)
- **Tập tin nguồn:** `src/v0_stage4_5.cpp` (`match_descriptors`)
- **Khoảng cách:** Hamming distance trên 4 từ `uint64_t` (`__builtin_popcountll(wA ^ wB)` hoặc `__popcll` trên CUDA).
- **Tìm Top-1 và Top-2:**
  - Với mỗi $i \in [0, |descA|-1]$, duyệt qua toàn bộ $j \in [0, |descB|-1]$.
  - Theo dõi khoảng cách gần nhất `first`, gần nhì `second`, chỉ số tốt nhất `best`.
  - **Quy tắc Tie-break:** So sánh nhỏ hơn nghiêm ngặt (`distance < first`), do đó nếu có nhiều $j$ cùng khoảng cách tối thiểu, chỉ số $j$ **nhỏ nhất** xuất hiện trước sẽ được chọn.
- **Kiểm định tỉ số Lowe (Lowe's Ratio Test):**
  - Điều kiện: $\text{first} < 0.75 \cdot \text{second}$ (so sánh nghiêm ngặt `<`).
  - *Lưu ý:* Phép nhân tránh chia cho 0; nếu cả 2 điểm gần nhất đều cách 0 bit ($\text{first} = \text{second} = 0$), tỉ số $0 < 0$ sai $\implies$ loại trừ trùng lặp giả tạo.
- **Đối sánh chéo hai chiều (Mutual Cross-check):**
  - Cập nhật song song mảng ánh xạ ngược $B \to A$: `reverse_distance[j]`, `reverse_best[j]`.
  - Tie-break ngược: khoảng cách bằng nhau thì giữ chỉ số $i$ nhỏ hơn (`distance < reverse_distance[j]`).
  - Cặp $(i, j)$ chỉ được giữ lại nếu `reverse_best[j] == i`.
- **Thứ tự mảng kết quả `matches`:** Xếp theo thứ tự tăng dần của chỉ số $i$ (chỉ số của đặc trưng thuộc ảnh A).

---

### 2.6 Stage 5 - Ước lượng Homography RANSAC (`estimate_homography_ransac`)
- **Tập tin nguồn:** `src/v0_stage4_5.cpp`
- **Tham số:** $N_{\max} = 2000$, $\text{threshold} = 3.0$ px, $\text{confidence} = 0.99$.
- **RNG Seed:** Khởi tạo cố định `std::mt19937 rng(0x54524943u)`.
- **Lấy mẫu 4 điểm tối thiểu:**
  - `std::uniform_int_distribution<size_t> pick(0, matches.size() - 1)`.
  - 4 chỉ số match phân biệt trong mẫu: `sample[0..3]`.
- **Thuật toán DLT 4 điểm chuẩn hóa (Hartley Normalized DLT):**
  1. Trọng tâm: $c_x = \text{mean}(x), c_y = \text{mean}(y)$.
  2. Tỉ lệ: $s = \sqrt{2} / \text{mean}(\text{hypot}(x - c_x, y - c_y))$.
  3. Kiểm tra vị trí tổng quát (General Position): diện tích tam giác tạo bởi bất kỳ 3 điểm nào không được $< 10^{-6}$ (không thẳng hàng).
  4. Lập ma trận $A^T A$ kích thước $9 \times 9$ từ các phương trình DLT xạ ảnh.
  5. Giải trị riêng nhỏ nhất bằng phép quay Jacobi (tối đa 4096 vòng lặp, hội tụ khi thành phần ngoài đường chéo $\le 10^{-13} \times \max(1, \text{scale})$).
  6. Biến đổi ngược chuẩn hóa: $H = T_A^{-1} H_{\text{norm}} T_B$.
  7. Chuẩn hóa theo phần tử $H[8]$: $H = H / H[8]$.
- **Đếm Inlier & Tiêu chí chọn mô hình:**
  - Sai số tái chiếu: $e = \text{hypot}(x_A' - x_A, y_A' - y_A)$ với $[x_A', y_A', 1]^T \sim H [x_B, y_B, 1]^T$.
  - Inlier nếu $e < 3.0$ px. Tổng sai số bình phương: $E = \sum_{\text{inliers}} e^2$.
  - Mô hình mới tốt hơn mô hình cũ nếu:
    $$|Inliers_{\text{new}}| > |Inliers_{\text{best}}| \quad \text{hoặc} \quad (|Inliers_{\text{new}}| == |Inliers_{\text{best}}| \;\land\; E_{\text{new}} < E_{\text{best}})$$
  - **Dừng sớm tương thích (Adaptive termination):**
    $$w = \frac{|Inliers|}{M}, \quad \text{miss} = 1 - w^4, \quad N_{\text{needed}} = \left\lceil \frac{\ln(1 - 0.99)}{\ln(\text{miss})} \right\rceil$$
    $$\text{limit} = \max(\text{iteration} + 1, N_{\text{needed}})$$
- **Tinh chỉnh (Refinement):**
  - Lặp tối đa 5 lượt trên toàn bộ tập inlier bằng normalized DLT. Chỉ chấp nhận nếu số inlier tăng hoặc sai số giảm.
- **Bắt buộc cho GPU Parity:** Vì RANSAC V0 phụ thuộc vào thứ tự dừng sớm ngẫu nhiên, GPU V1 nên sinh trước mảng chỉ số mẫu trên CPU từ seed `0x54524943u`, GPU đánh giá song song, sau đó CPU/luồng điều phối tái hiện lại đúng logic dừng sớm tuần tự để đạt kết quả ma trận $H$ khớp tuyệt đối ($< 0.01$ px).

---

### 2.7 Stage 6 - Biến đổi ngược & Hòa trộn Feathering (`warp_and_blend`)
- **Tập tin nguồn:** `src/v0_stage6.cpp`
- **Mô hình chiếu:** Mặc định Planar (`params.cylindrical == false`).
- **Chuẩn hóa ma trận:** Chuẩn hóa $H$ sao cho $H[8] = 1.0$ (nếu khả dĩ).
- **Hộp bao Canvas & Gốc tọa độ:**
  - Chiếu 4 góc của ảnh $B$: $(0,0), (W_B-1, 0), (0, H_B-1), (W_B-1, H_B-1)$ qua $H$.
  - Lấy $\min, \max$ tọa độ cùng với 4 góc của ảnh $A$: $[0, W_A-1] \times [0, H_A-1]$.
  - Gốc tọa độ: $\text{origin}_x = \lfloor \min_x \rfloor, \; \text{origin}_y = \lfloor \min_y \rfloor$.
  - Kích thước canvas:
    $$W_{\text{canvas}} = \lceil \max_x \rceil - \lfloor \min_x \rfloor + 1$$
    $$H_{\text{canvas}} = \lceil \max_y \rceil - \lfloor \min_y \rfloor + 1$$
  - Kiểm tra vượt ngưỡng: $W_{\text{canvas}} \times H_{\text{canvas}} \le \min(10^8, 8.0 \cdot (W_A + W_B) \cdot \max(H_A, H_B))$.
- **Duyệt Canvas & Biến đổi ngược:**
  - Tọa độ mục tiêu trong hệ quy chiếu A: $a_x = \text{origin}_x + dx, \; a_y = \text{origin}_y + dy$.
  - Kiểm tra thuộc ảnh A: $\text{in\_a} \iff 0 \le a_x \le W_A - 1 \;\land\; 0 \le a_y \le H_A - 1$.
  - Chiếu ngược tìm tọa độ trong ảnh B: $[b_x, b_y, 1]^T \sim H^{-1} [a_x, a_y, 1]^T$.
  - Kiểm tra thuộc ảnh B: $\text{in\_b} \iff 0 \le b_x \le W_B - 1 \;\land\; 0 \le b_y \le H_B - 1$.
  - Nếu $\neg \text{in\_a} \land \neg \text{in\_b}$: pixel đen $(0, 0, 0)$.
- **Hòa trộn dải mềm (Feathering Blend):**
  - Hàm khoảng cách tới biên:
    $$\text{border\_dist}(x, y, W, H) = \min( \min(x, W-1-x), \min(y, H-1-y) ) + 1.0f$$
  - Trọng số:
    $w_A = \text{in\_a} \;?\; \text{border\_dist}(a_x, a_y, W_A, H_A) : 0.0f$
    $w_B = \text{in\_b} \;?\; \text{border\_dist}(b_x, b_y, W_B, H_B) : 0.0f$
- **Lấy mẫu màu:**
  - Ảnh A (Planar): Đọc màu trực tiếp tại chỉ số nguyên $I_A( \lfloor a_x \rfloor, \lfloor a_y \rfloor )$.
  - Ảnh B: Nội suy song tuyến (Bilinear interpolation) từ $I_B$:
    $$x_0 = \lfloor b_x \rfloor, \; y_0 = \lfloor b_y \rfloor, \; x_1 = \min(x_0+1, W_B-1), \; y_1 = \min(y_0+1, H_B-1)$$
    $$f_x = b_x - x_0, \; f_y = b_y - y_0$$
    $$\text{top} = (1 - f_x) I_B(x_0, y_0) + f_x I_B(x_1, y_0)$$
    $$\text{bottom} = (1 - f_x) I_B(x_0, y_1) + f_x I_B(x_1, y_1)$$
    $$I_B(b_x, b_y) = (1 - f_y) \text{top} + f_y \text{bottom}$$
  - Màu hòa trộn cho mỗi kênh $c \in \{0, 1, 2\}$:
    $$\text{out}(dx, dy, c) = \text{clamp\_u8}\left( \frac{w_A \cdot I_A + w_B \cdot I_B}{w_A + w_B} \right)$$

---

## 3. CHECKLIST KIỂM ĐỊNH TÍNH TƯƠNG ĐỒNG (PARITY AUDIT CHECKLIST)

Khi cài đặt hoặc kiểm tra bất kỳ kernel GPU nào, kỹ sư phụ trách phải đối chiếu theo bảng sau:

| STT | Hạng mục | Quy định bắt buộc | Nguy cơ sai lệch trên GPU & Cách khắc phục |
|---|---|---|---|
| 1 | FMA (Fused Multiply-Add) | Phép nhân và cộng tách biệt | Dùng cờ `--fmad=false` khi build V1 để tránh khác biệt độ chính xác với x86-64 |
| 2 | Gauss Convolution | Đơn luồng tách 2 pass | Nhân kernel từ constant memory; không ép u8 giữa pass ngang và dọc |
| 3 | Sobel Order | Thứ tự toán tử cộng/trừ | Giữ đúng thứ tự cộng trong biểu thức $G_x, G_y$ như V0 |
| 4 | Harris NMS | Điều kiện so sánh `>` | So sánh nghiêm ngặt; bỏ qua lân cận $(0,0)$ |
| 5 | Top-K 2000 | Giảm dần theo $R$, tăng theo $y$, $x$ | Khóa 64-bit: $(\text{sortable}(R) \ll 32) \mid (0\text{xFFFFFFFF} - idx)$ |
| 6 | BRIEF Offsets | LCG seed `0x13579BDFu` | Sinh trước trên CPU rồi copy vào `__constant__` |
| 7 | Hamming & Lowe | $d < 0.75 \cdot d_2$; tie-break chỉ số bé | Dùng `__popcll`; chỉ số bé hơn giữ quyền ưu tiên khi hòa khoảng cách |
| 8 | RANSAC Sampling | RNG seed `0x54524943u` | Sinh danh sách mẫu trên Host hoặc kiểm soát seed xác định trên Device |
| 9 | Bilinear Sampling | Trọng số $f_x, f_y$ chính xác | Không dùng texture hardware filtering ở V1 vì bộ lọc texture làm lệch bit so với CPU |
| 10 | Feathering Weight | $\min(x, W-1-x, \dots) + 1.0f$ | Giữ nguyên float và công thức cộng 1.0f |
