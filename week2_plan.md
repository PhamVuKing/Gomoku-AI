# Kế hoạch Triển khai Chi tiết Tuần 2: Cốt lõi Tìm kiếm, Hàm Đánh giá & Tối ưu Hiệu năng (Gumoku AI)

## 1. Mục tiêu Tuần 2 (Goal Description)
Tiếp nối nền móng sạch từ Tuần 1 (29/29 unit tests pass, `V1Minimax` depth 2 đạt 100% winrate trước `V0Random` ở tốc độ ~15.000 nodes/sec Python thuần), mục tiêu của **Tuần 2** theo [plan.md](plan.md) là xây dựng **AI có tư duy chiến thuật sắc nét** (nhận diện chính xác các mẫu quân Gomoku, biết chặn chuỗi 3/4, tạo nước đôi tấn công) và **đột phá tốc độ tìm kiếm** nhờ kết hợp **Alpha-Beta Pruning**, **Move Ordering**, **Transposition Table (Zobrist Hashing)** và biên dịch mã máy bằng **Numba (`@njit`)**.

**Milestone cuối Tuần 2 (Nghiệm thu bắt buộc):**
1. **Bảo toàn phiên bản cũ (Versioning):** Giữ nguyên `v0_random.py` và `v1_minimax.py` làm mốc đối chứng (tuyệt đối không ghi đè).
2. **Đúng đắn thuật toán 100%:** Toàn bộ Unit Test (Engine + Zobrist Hash, Move Generator, Heuristic Patterns, Search `v2`/`v3`, Arena) pass 100%.
3. **Vượt trội về sức mạnh chơi cờ:** Trên Arena (luân phiên đi tiên/hậu, 0 lỗi):
   - `v2_alphabeta` thắng áp đảo `v1_minimax`.
   - `v3_optimized` thắng áp đảo cả `v2_alphabeta` và `v1_minimax`.
4. **Bằng chứng định lượng khoa học (lưu tại `reports/week2.md`):**
   - **Ablation Study (cùng độ sâu tìm kiếm):** Đo số nút duyệt giảm rõ rệt qua từng tầng tối ưu: `Minimax` → `+ Alpha-Beta` → `+ Move Ordering` → `+ Transposition Table`.
   - **Hiệu năng Numba (`@njit`):** Tốc độ `Nodes/sec` tăng gấp nhiều lần so với Python thuần (~15.000 nodes/sec ở Tuần 1), cho phép `v3` duyệt mượt độ sâu **4** trong giới hạn thời gian hợp lý.

---

## 2. Những điểm kỹ thuật trọng yếu cần chốt ngay Ngày 1 (Critical Design Decisions)

> [!IMPORTANT]
> **1. Chuẩn hóa môi trường `.venv` (Python 3.12) & cài đặt `numba`:**
> Tuần 1 các thư viện đang được cài rời trên Python 3.13 và chưa có `.venv`. Trước khi code Tuần 2, cả 3 thành viên **bắt buộc** dùng **Python 3.12** tạo `.venv`, mở comment `numba>=0.59.0` trong `requirements.txt` và cài đồng bộ để tránh lỗi tương thích `numba`/`llvmlite`.

> [!WARNING]
> **2. Thiết kế "2 Tầng" (Two-Layer Architecture) để tương thích Numba `@njit` ngay từ đầu:**
> Numba `@njit` **không biên dịch được** class Python (`Board`), `dict`, `set`, hay `list[tuple]`. Nếu viết `move_generator` và `eval_heuristic` theo kiểu Python thuần rồi cuối tuần mới gắn `@njit` sẽ phải viết lại toàn bộ code.
> - **Giải pháp bắt buộc:** Mọi hàm lõi nóng (`move_generator`, `eval_heuristic`, `search_alphabeta`) đều tách thành:
>   1. **Tầng Kernel (`*_numba`):** Chỉ nhận mảng NumPy (`grid: np.int8[15, 15]`, `weights: np.float64[K]`, `zobrist_table: np.uint64[15, 15, 3]`, bảng TT dạng mảng cố định) và số nguyên/thực cơ bản.
>   2. **Tầng Wrapper Python:** Nhận `Board` và `dict`/`configs/weights.json`, chuyển đổi sang mảng NumPy rồi gọi tầng Kernel.
> - **Lưu ý Warm-up JIT:** Lần gọi đầu tiên của `@njit` mất ~1–3 giây biên dịch mã máy. Phải có hàm `warmup()` chạy 1 lần trước khi Arena bấm giờ benchmark.

> [!TIP]
> **3. Thiết kế `eval_heuristic.py` theo dạng Vector Đặc trưng tuyến tính để sẵn sàng cho Tuần 3 (Texel Tuning):**
> Thay vì cộng điểm cứng rải rác trong vòng lặp, tách hàm đánh giá thành 2 bước rõ ràng:
> - `extract_features(grid, root_player) -> np.ndarray` (đếm hiệu số lượng từng mẫu quân: mình trừ đối thủ).
> - `score = np.dot(features, weights_array)`.
> Với thiết kế này, sang Tuần 3 khi chạy **Texel Tuning (Logistic Regression)** trên Colab/Kaggle, Thành viên 3 chỉ cần gọi thẳng `extract_features` mà **không cần sửa lại logic nhận diện mẫu quân**.

> [!NOTE]
> **4. Kỷ luật Git Tuần 2 (Bắt buộc nhánh riêng + Pull Request):**
> Tuần 2 có sự phụ thuộc chéo giữa `board.py` (TV1), `move_generator.py` (TV1), `eval_heuristic.py` (TV3) và `v2`/`v3` (TV2). Cả 3 thành viên **tuyệt đối không push trực tiếp lên `main`**; mọi tính năng phải làm trên nhánh riêng (`feat/w2-...`) và merge qua Pull Request sau khi pass toàn bộ test.

---

## 3. Hợp đồng Giao diện Tuần 2 (Week 2 Interface Contracts)

Cả 3 thành viên chốt cứng 4 giao diện dưới đây vào **Ngày 1** để có thể lập trình song song mà không chờ nhau:

### Contract 1: Zobrist Hashing trong `engine/board.py` (TV1 cung cấp)
- Hằng số cấp module (sinh cố định bằng `np.random.default_rng(2026)` để tái lập 100%):
  - `ZOBRIST_TABLE: np.ndarray` — `shape=(15, 15, 3)`, `dtype=np.uint64` (chỉ số `1` cho Đen, `2` cho Trắng; lớp `0` bằng `0`).
  - `ZOBRIST_TURN: np.uint64` — khóa XOR mỗi khi đổi lượt đi.
- Thuộc tính mới trên `Board`:
  - `self.zobrist_hash: np.uint64` (khởi tạo `np.uint64(0)` khi bàn trống, cập nhật $O(1)$ bằng phép `^=` trong `make_move` và `undo_move`, sao chép trong `copy()`, đặt lại `0` trong `reset()`).
- Hàm tiện ích: `compute_zobrist_hash(grid: np.ndarray, current_player: int) -> np.uint64` dùng để kiểm chứng bất biến trong test và khởi tạo hash trong kernel Numba.

### Contract 2: Move Generator trong `engine/move_generator.py` (TV1 cung cấp)
- Tầng Kernel (`@njit`):
  ```python
  @njit(cache=True)
  def generate_moves_numba(grid: np.ndarray, radius: int = 2) -> np.ndarray:
      """Trả về mảng np.int32 shape (N, 2) chứa các tọa độ (row, col) ứng viên.
      Nếu bàn cờ trống, trả về [[size // 2, size // 2]]."""
  ```
- Tầng Wrapper Python:
  ```python
  def generate_candidate_moves(board: Board, radius: int = 2) -> list[tuple[int, int]]:
      """Wrapper trả về list[(row, col)] từ Board."""
  ```

### Contract 3: Trọng số & Hàm Đánh giá trong `configs/weights.json` & `ai/eval_heuristic.py` (TV3 cung cấp)
- Thứ tự vector đặc trưng cố định (`FEATURE_NAMES`, độ dài `9`, `dtype=np.float64`):
  ```python
  FEATURE_NAMES = (
      "five",            # 0: >= 5 quân liên tiếp (thắng tuyệt đối)
      "open_four",       # 1: _ X X X X _ (mở 2 đầu -> chắc thắng lượt sau)
      "closed_four",     # 2: O X X X X _ hoặc 4 đứt quãng (X X _ X X, X _ X X X)
      "open_three",      # 3: _ X X X _ hoặc 3 đứt quãng mở (_ X _ X X _)
      "closed_three",    # 4: O X X X _ (chặn 1 đầu)
      "open_two",        # 5: _ X X _ (hoặc _ X _ X _)
      "closed_two",      # 6: O X X _
      "double_threat",   # 7: Điểm thưởng thế cờ có >= 2 đe dọa lớn (4+4, 4+mở 3, mở 3+mở 3)
      "center_control",  # 8: Tổng điểm kiểm soát gần trung tâm bàn cờ
  )
  ```
- Cấu trúc `configs/weights.json`:
  ```json
  {
    "version": "manual_v2",
    "defense_multiplier": 1.15,
    "weights": {
      "five": 1000000.0,
      "open_four": 100000.0,
      "closed_four": 12000.0,
      "open_three": 10000.0,
      "closed_three": 1000.0,
      "open_two": 300.0,
      "closed_two": 40.0,
      "double_threat": 25000.0,
      "center_control": 5.0
    }
  }
  ```
  *(Giải thích `defense_multiplier = 1.15`: Khi chấm điểm ở trạng thái tĩnh, đe dọa của đối thủ được nhân thêm hệ số phòng thủ nhẹ để AI ưu tiên chặn khi nguy hiểm ngang nhau — đặc biệt hữu ích khi tìm kiếm dừng ở độ sâu chẵn/lẻ cố định).*
- Hàm giao tiếp chuẩn trong `ai/eval_heuristic.py`:
  - `load_weights(path: str = "configs/weights.json") -> tuple[np.ndarray, float]`
  - `@njit(cache=True) def extract_features_numba(grid: np.ndarray, root_player: int, defense_multiplier: float = 1.15) -> np.ndarray`
  - `@njit(cache=True) def evaluate_grid_numba(grid: np.ndarray, root_player: int, weights_arr: np.ndarray, defense_multiplier: float = 1.15) -> float`
  - `def evaluate_board(board: Board, root_player: int, weights_arr: np.ndarray | None = None, defense_multiplier: float = 1.15) -> float`

### Contract 4: Search Stats mở rộng cho `v2`, `v3` & `training/arena.py` (TV2 & TV3 thống nhất)
- Giữ nguyên 4 khóa bắt buộc trong `BaseAgent.last_stats`: `"nodes"`, `"depth"`, `"time"`, `"score"`.
- Bổ sung các khóa tùy chọn (optional) trong `last_stats` (Arena đọc an toàn qua `.get(..., 0)`):
  - `"cutoffs"`: số lần xảy ra cắt tỉa Alpha-Beta (`beta <= alpha`).
  - `"tt_hits"`: số lần tra trúng Transposition Table và tái sử dụng được giá trị.
  - `"tt_move_hits"`: số lần lấy được `best_move` từ TT để xếp lên đầu Move Ordering.

---

## 4. Kiến thức & Kỹ thuật cần học và nắm vững trong Tuần 2

### 4.1. Kiến thức nền tảng chung (Cả 3 thành viên bắt buộc nắm)
| Chủ đề | Nội dung cụ thể cần hiểu bản chất | Áp dụng trong Tuần 2 |
| :--- | :--- | :--- |
| **Numba JIT (`@njit`)** | Cách Numba biên dịch hàm Python/NumPy sang mã máy LLVM, khái niệm *nopython mode*, kiểu dữ liệu tĩnh (`int8`, `int32`, `uint64`, `float64`), và *warm-up overhead*. | Tăng tốc lõi `move_generator`, `eval_heuristic`, `search_alphabeta` lên gấp 10–50 lần. |
| **Phân tích Ablation Study** | Phương pháp khoa học bật từng kỹ thuật một (`v1` → `v2` → `v3_no_tt` → `v3_full`) trên cùng bộ thế cờ/cùng độ sâu để chứng minh đóng góp thực sự của từng kỹ thuật. | Tạo bảng số liệu thuyết phục cho báo cáo Tuần 2 và đồ án cuối kỳ. |
| **Chiến thuật Gomoku cơ bản** | Khái niệm **Mở 4** (Live 4), **Chặn 4 / 4 đứt quãng** (Dead/Broken 4), **Mở 3 / 3 đứt quãng** (Live/Broken 3), **Nước đôi** (Fork: 4-3, 3-3, 4-4) và **nhịp đi (Tempo)**. | Thiết kế trọng số Heuristic chuẩn xác và viết bộ test chiến thuật cho `v2`/`v3`. |
| **Git Workflow nâng cao** | Làm việc theo nhánh tính năng, `git pull --rebase` / merge `main` vào nhánh để đồng bộ sớm, xử lý PR review nhỏ gọn. | Tích hợp 3 mô-đun phụ thuộc nhau mà không xung đột. |

### 4.2. Kiến thức & Kỹ thuật chuyên sâu theo Thành viên

#### A. Thành viên 1 — Zobrist Hashing, Move Generator & Tối ưu Engine (`engine/`)
1. **Zobrist Hashing (Kỹ thuật băm trạng thái bàn cờ chuẩn quốc tế):**
   - **Bản chất:** Gán mỗi cặp `(ô (r, c), màu quân p)` một số nguyên ngẫu nhiên 64-bit (`uint64`) độc lập. Mã băm của cả bàn cờ là phép **XOR (`^`)** của tất cả quân đang có trên bàn (kèm XOR khóa lượt đi).
   - **Tính chất vàng của XOR:**
     - *Giao hoán & kết hợp:* `A ^ B == B ^ A` → Dù các quân được đánh theo thứ tự nào, cùng một thế cờ sẽ ra **chính xác cùng 1 mã băm** (nhận ra Transposition!).
     - *Tự nghịch đảo:* `H ^ X ^ X == H` → Khi `make_move` chỉ cần XOR 1 lần ($O(1)$); khi `undo_move` chỉ cần XOR lại đúng khóa đó ($O(1)$), không bao giờ phải quét lại 225 ô!
   - **Cẩn trọng với kiểu `np.uint64`:** Trong NumPy/Numba, phải dùng thống nhất `np.uint64` (tránh trộn `int` Python có dấu gây `TypeError` hoặc tràn số khi ép kiểu).
2. **Sinh nước đi vùng lân cận tối ưu (Bounded Radius-2 Move Generator):**
   - Thay vì dùng `set()` Python (chậm và không dùng được trong `@njit`), dùng mảng đánh dấu `visited = np.zeros((15, 15), dtype=np.uint8)` và mảng kết quả cấp phát sẵn `moves = np.empty((225, 2), dtype=np.int32)` kèm biến đếm `count`.
   - Chỉ quét những ô có quân (`grid[r, c] != 0`), đánh dấu các ô trống trong vùng `[r-radius..r+radius] × [c-radius..c+radius]` (cắt biên `max(0, ...)` / `min(size-1, ...)`).
   - **Mẹo hay:** Đưa luôn hàm `check_win_numba(grid, r, c, player)` vào `engine/` để TV2 có thể gọi trực tiếp bên trong `@njit` search loop!

#### B. Thành viên 2 — Alpha-Beta, Move Ordering, Transposition Table & Numba (`ai/search_alphabeta.py`, `v2`, `v3`)
1. **Alpha-Beta Pruning & Công thức Negamax:**
   - Hiểu sâu ý nghĩa của cửa sổ tìm kiếm `[alpha, beta]`:
     - `alpha`: điểm tốt nhất mà người chơi hiện tại (MAX) **chắc chắn đã đảm bảo được**.
     - `beta`: điểm tốt nhất mà đối thủ (MIN) **chắc chắn không cho ta vượt quá**.
     - Khi `alpha >= beta` → **Cắt tỉa (Beta Cutoff)**: nhánh hiện tại vô ích vì đối thủ sẽ không bao giờ chọn đi vào nhánh này.
   - **Negamax (rất nên dùng!):** Vì Gomoku là trò chơi Zero-sum đối xứng, có thể gộp nhánh MAX và MIN thành 1 hàm đệ quy duy nhất: `score = -negamax(depth - 1, -beta, -alpha)` — code ngắn một nửa, ít bug dấu và cực dễ tích hợp TT!
2. **Move Ordering (Yếu tố quyết định 80% sức mạnh của Alpha-Beta):**
   - Lý thuyết: Nếu thứ tự nước đi tệ nhất, Alpha-Beta vẫn tốn $O(b^d)$ như Minimax; nếu thứ tự gần tối ưu, độ phức tạp giảm xuống gần $O(b^{d/2})$ (gấp đôi độ sâu tìm kiếm trong cùng thời gian!).
   - Chiến lược sắp xếp nước đi thực dụng cho `v3`:
     1. **Hạng 1 (Ưu tiên tuyệt đối):** `tt_best_move` lấy từ Transposition Table (nếu có).
     2. **Hạng 2:** Điểm chiến thuật cục bộ nhanh (local move score): ước lượng nhanh 4 trục quanh đúng ô `(r, c)` xem nước đó có tạo chuỗi 5/4/3 cho mình hoặc chặn chuỗi 4/3 của đối thủ hay không ($O(1)$ cho mỗi ứng viên, rất nhẹ!).
     3. **Hạng 3:** Phá hòa theo khoảng cách gần tâm bàn cờ.
3. **Transposition Table (Bảng băm thế cờ) dùng mảng cố định cho Numba:**
   - Không dùng `dict` Python bên trong `@njit`; cấp phát mảng NumPy cố định `TT_SIZE = 1 << 20` (1.048.576 ô, dùng phép toán bit `idx = zobrist_hash & (TT_SIZE - 1)` cực nhanh).
   - 5 mảng song song (Structure of Arrays — rất thân thiện cache CPU & Numba):
     - `tt_keys: np.uint64[TT_SIZE]` (lưu full hash để kiểm tra va chạm hash collision)
     - `tt_depths: np.int8[TT_SIZE]` (khởi tạo `-1` nghĩa là ô trống)
     - `tt_scores: np.float64[TT_SIZE]`
     - `tt_flags: np.int8[TT_SIZE]` (`0 = EMPTY`, `1 = EXACT`, `2 = LOWERBOUND`, `3 = UPPERBOUND`)
     - `tt_best_r: np.int8[TT_SIZE]`, `tt_best_c: np.int8[TT_SIZE]`
   - **Quy tắc tra cứu TT chuẩn (tránh sai lệch Alpha-Beta):**
     - Chỉ dùng điểm khi `tt_keys[idx] == h` và `tt_depths[idx] >= depth`:
       - `EXACT` → trả về ngay `tt_scores[idx]`.
       - `LOWERBOUND` → `alpha = max(alpha, tt_scores[idx])`.
       - `UPPERBOUND` → `beta = min(beta, tt_scores[idx])`.
       - Nếu `alpha >= beta` → cắt tỉa trả về `tt_scores[idx]`.
     - **Chính sách thay thế (Replacement Policy):** Ghi đè khi ô trống, hoặc cùng `key`, hoặc `depth >= tt_depths[idx]` (*depth-preferred* — giữ lại các nút tính sâu tốn công hơn).
   - **Xử lý điểm thắng khi lưu TT:** Dùng `WIN_SCORE - ply` (ưu tiên thắng sớm, kéo dài thua muộn). Khi lưu điểm thắng vào TT hoặc rút ra, cần lưu ý không lưu nhầm điểm phụ thuộc `ply` tuyệt đối (hoặc dùng `WIN_SCORE + depth` tương đối theo độ sâu còn lại — rất gọn và an toàn với TT!).

#### C. Thành viên 3 — Thiết kế Heuristic Gomoku, Trọng số & Hệ thống Benchmark/Elo (`ai/eval_heuristic.py`, `configs/`, `training/`)
1. **Nhận diện mẫu quân theo tuyến (Line Scanning — 4 trục hướng):**
   - Thay vì quét quanh từng ô trong `move_history` (dễ bỏ sót chuỗi đứt quãng như `X X _ X X`), kỹ thuật chuẩn nhất cho Gomoku là **quét toàn bộ các đường thẳng (lines)** trên bàn 15×15:
     - 15 hàng ngang + 15 cột dọc + 21 đường chéo chính (độ dài $\ge 5$) + 21 đường chéo phụ (độ dài $\ge 5$) = **chỉ 72 đường thẳng!**
   - Trên mỗi đường thẳng (độ dài 5–15 ô), trượt cửa sổ hoặc nén đoạn liên tiếp (run-length / 5-cell & 6-cell pattern matching) để nhận diện chính xác cả **chuỗi liền** lẫn **chuỗi đứt quãng** (`X _ X X X`, `X X _ X X`, `_ X _ X X _`) mà **không bao giờ đếm trùng**!
   - Phát hiện **Nước đôi (Double Threat)**: Đếm tổng số đe dọa lớn (`open_four + closed_four + open_three`) của mỗi bên; nếu `>= 2` (ví dụ có đồng thời hai Mở 3, hoặc một Chặn 4 + một Mở 3) → cộng thêm đặc trưng `double_threat = 1.0`.
2. **Thiết kế thang trọng số phân tầng (Hierarchical Weighting):**
   - Quy tắc vàng: Không để tổng nhiều chuỗi nhỏ lấn át một mối đe dọa chí tử (`5 × open_two < open_three`, `3 × open_three < open_four`, `5 × open_four < five`).
   - Toàn bộ trọng số lưu tách bạch trong `configs/weights.json` (không hard-code trong code tìm kiếm).
3. **Hệ thống Elo & Benchmark đối chứng trong `training/arena.py`:**
   - Công thức Elo chuẩn cho 2 bot có điểm $R_A, R_B$:
     $$E_A = \frac{1}{1 + 10^{(R_B - R_A)/400}}, \quad R'_A = R_A + K \cdot (S_A - E_A)$$
     với $S_A \in \{1, 0.5, 0\}$ và $K = 32$ (khởi tạo `v0 = 1000`).
   - Mở rộng Arena đo thêm **Nodes/sec** (`total_nodes / total_thinking_time`), tổng **cutoffs**, tổng **tt_hits**, và hỗ trợ chạy nhanh giải đấu vòng tròn (`v0`, `v1`, `v2`, `v3`).

---

## 5. Phân công & Lộ trình thực hiện theo ngày trong Tuần 2

| Ngày | Mục tiêu chung | Thành viên 1 (Engine & Zobrist) | Thành viên 2 (Search `v2` & `v3`) | Thành viên 3 (Heuristic & Arena) |
| :--- | :--- | :--- | :--- | :--- |
| **Ngày 1** | Môi trường & Chốt Contract | Dựng `.venv` Py 3.12, mở `numba` trong `requirements.txt`, chốt Contract 1 & 2. Tạo nhánh `feat/w2-engine`. | Chốt Contract 4, đọc kỹ Negamax + Alpha-Beta + TT, thiết kế kiến trúc `search_alphabeta.py`. Tạo nhánh `feat/w2-search`. | Chốt Contract 3 (`FEATURE_NAMES` & `weights.json`), thiết kế thuật toán quét 72 đường thẳng. Tạo nhánh `feat/w2-eval`. |
| **Ngày 2–3** | Hoàn thiện Engine & Heuristic (Merge sớm!) | Code Zobrist Hash trong `board.py` + `move_generator.py` (`radius=2`, có `@njit`) + `check_win_numba`. Viết `test_engine.py` (Zobrist) & `test_move_generator.py`. **Mở PR & merge cuối Ngày 3.** | Code lõi Alpha-Beta & Move Ordering + TT (cấu trúc mảng cố định) trong `search_alphabeta.py`; viết test xác minh Alpha-Beta cho kết quả giống hệt Minimax trên bàn nhỏ 5×5. | Code `configs/weights.json` & `ai/eval_heuristic.py` (cả `extract_features_numba` & `evaluate_grid_numba` với `@njit`). Viết `test_eval_heuristic.py` (test đủ mẫu liền & đứt quãng). **Mở PR & merge cuối Ngày 3.** |
| **Ngày 4–5** | Tích hợp `v2`, `v3` & Tăng tốc Numba | Hỗ trợ TV2 tối ưu mảng/kiểu dữ liệu cho `@njit`, kiểm tra tốc độ `move_generator` Python vs Numba; review PR của TV3. | Pull `main` mới (đã có Engine + Heuristic). Hoàn thiện `v2_alphabeta.py` và `v3_optimized.py` (Move Ordering + TT + `@njit` + `warmup()`). Viết `test_search_v2_v3.py`. | Nâng cấp `training/arena.py`: hỗ trợ CLI cho `v2`/`v3`, tính `Nodes/sec`, `cutoffs`, `tt_hits`, Elo và chế độ đấu nhiều cặp (`--tournament`). |
| **Ngày 6** | Tích hợp, Tinh chỉnh & Ablation Study | Review PR của TV2, chạy kiểm thử hồi quy toàn bộ `tests/` (đảm bảo UI & `v0`/`v1` không bị ảnh hưởng). | Tinh chỉnh Move Ordering & TT (kiểm tra tỷ lệ TT hit, sửa bug biên nếu có), mở PR & merge `v2`/`v3` về `main`. | Chạy Ablation Study (cùng depth: Minimax vs AB vs AB+MO vs AB+MO+TT; Python vs `@njit`) để tinh chỉnh trọng số `weights.json` nếu thấy điểm mù chiến thuật. |
| **Ngày 7** | Benchmark chính thức & Chốt Milestone | Kiểm tra lại toàn bộ tài liệu & độ sạch repo trên `main`. | Kiểm tra độ sâu & tốc độ thực tế của `v3` trên các thế cờ trung cuộc phức tạp. | Chạy giải đấu chính thức (`v2 vs v1`, `v3 vs v2`, `v3 vs v1` — mỗi cặp 20–50 ván đảo màu), xuất bảng Elo & viết báo cáo `reports/week2.md`. |

---

## 6. Kiến trúc & Các thay đổi đề xuất (Proposed Changes)

### Kiến trúc luồng tương tác Tuần 2 (2 tầng Python + Numba `@njit`)
```mermaid
flowchart TB
    subgraph Config["Cấu hình"]
        W["configs/weights.json\n(Trọng số thủ công v2)"]
    end

    subgraph Engine["Core Engine (TV1)"]
        B["engine/board.py\n(Board + Zobrist Hash O(1))"]
        MG["engine/move_generator.py\n(generate_moves_numba @njit, radius=2)"]
    end

    subgraph Eval["Heuristic Evaluation (TV3)"]
        EH["ai/eval_heuristic.py\n(Quét 72 đường, @njit\nextract_features -> np.dot(w))"]
    end

    subgraph Search["Search Engine & Bots (TV2)"]
        AB["ai/search_alphabeta.py\n(Negamax + Alpha-Beta + Move Ordering\n+ Fixed-size TT + @njit)"]
        V2["ai/bots/v2_alphabeta.py\n(Alpha-Beta + Heuristic)"]
        V3["ai/bots/v3_optimized.py\n(+ Move Ordering + TT + Numba)"]
        V2 --> AB
        V3 --> AB
    end

    subgraph Bench["Benchmark & Báo cáo (TV3)"]
        AR["training/arena.py\n(CLI v0..v3, Elo, Nodes/sec, Cutoffs)"]
        RP["reports/week2.md\n(Ablation Study & Bảng Elo)"]
        AR --> RP
    end

    W --> EH
    B --> MG
    MG --> AB
    EH --> AB
    B --> AB
    V2 --> AR
    V3 --> AR
```

---

### Component 1: Môi trường & Cấu hình
#### [MODIFY] `requirements.txt`
Mở comment `numba>=0.59.0` cho Tuần 2 (giữ nguyên các thư viện Tuần 1).

#### [NEW] `configs/weights.json`
Lưu bộ trọng số khởi tạo thủ công cho 9 đặc trưng mẫu quân và `defense_multiplier`.

---

### Component 2: Core Engine & Move Generator (`engine/` — Thành viên 1)
#### [MODIFY] `engine/board.py`
- Khởi tạo bảng băm `ZOBRIST_TABLE` (`15x15x3`, `uint64`, seed cố định `2026`) và `ZOBRIST_TURN` (`uint64`).
- Thêm thuộc tính `self.zobrist_hash: np.uint64` vào `Board`.
- Cập nhật `make_move`, `undo_move`, `copy`, `reset` để duy trì `zobrist_hash` ở $O(1)$.
- Bổ sung hàm `@njit` `check_win_numba(grid, row, col, player) -> bool` (hoặc đặt trong module helper của `engine/`) để `search_alphabeta` gọi trực tiếp không cần tạo đối tượng Python.

#### [NEW] `engine/move_generator.py`
- `generate_moves_numba(grid, radius=2) -> np.ndarray`: Quét nhanh các ô trống trong bán kính `radius` quanh quân hiện có; trả về `[[7, 7]]` nếu bàn trống.
- `generate_candidate_moves(board, radius=2) -> list[tuple[int, int]]`: Wrapper Python chuẩn cho test và bot.

---

### Component 3: Hàm Đánh giá Heuristic (`ai/eval_heuristic.py` — Thành viên 3)
#### [NEW] `ai/eval_heuristic.py`
- `load_weights(path="configs/weights.json") -> tuple[np.ndarray, float]`
- `extract_features_numba(grid, root_player, defense_multiplier=1.15) -> np.ndarray`:
  - Quét toàn bộ 72 tuyến đường (15 hàng, 15 cột, 42 đường chéo có độ dài $\ge 5$).
  - Nhận diện đầy đủ: `five`, `open_four`, `closed_four` (cả liền lẫn đứt quãng 1 ô), `open_three` (cả liền lẫn đứt quãng mở 2 đầu), `closed_three`, `open_two`, `closed_two`.
  - Tính `double_threat` khi một bên có $\ge 2$ đe dọa lớn đồng thời.
  - Tính `center_control` dựa trên khoảng cách Manhattan tới tâm `(7, 7)`.
  - Trả về vector hiệu: `my_features - defense_multiplier * opp_features` (riêng `five` và `center_control` giữ đối xứng 1:1).
- `evaluate_grid_numba(grid, root_player, weights_arr, defense_multiplier=1.15) -> float`
- `evaluate_board(board, root_player, ...) -> float`: Wrapper tiện lợi cho `Board`.

---

### Component 4: Search Engine & Bots `v2`, `v3` (`ai/` — Thành viên 2)
#### [NEW] `ai/search_alphabeta.py`
- Cài đặt lõi tìm kiếm Negamax + Alpha-Beta biên dịch bằng `@njit`, có cờ bật/tắt tính năng (`use_move_ordering: bool`, `use_tt: bool`) để:
  - Dùng chung một mã nguồn lõi sạch, không trùng lặp.
  - Phục vụ trực tiếp **Ablation Study** công bằng trên cùng bộ máy!
- Cài đặt **Local Move Scoring** cho Move Ordering (`score_moves_numba`) chấm điểm cực nhanh từng ô ứng viên (ưu tiên `tt_move`, tạo/chặn 5, tạo/chặn 4, tạo/chặn 3, gần tâm).
- Cài đặt **Fixed-Size Transposition Table** (`TT_SIZE = 1 << 20`, 6 mảng NumPy song song) hỗ trợ đầy đủ 3 cờ `EXACT`, `LOWERBOUND`, `UPPERBOUND` và chính sách thay thế *depth-preferred*.
- Cung cấp hàm `warmup_search()` để biên dịch trước các hàm `@njit` trước khi đo giờ.

#### [NEW] `ai/bots/v2_alphabeta.py`
- Kế thừa `BaseAgent`, mặc định `depth=3`, `radius=2`.
- Dùng `search_alphabeta` với `use_move_ordering=False, use_tt=False` + `eval_heuristic` (`configs/weights.json`).
- Ghi nhận đầy đủ `last_stats` (`nodes`, `depth`, `time`, `score`, `cutoffs`).

#### [NEW] `ai/bots/v3_optimized.py`
- Kế thừa `BaseAgent`, mặc định `depth=4`, `radius=2`.
- Dùng `search_alphabeta` với `use_move_ordering=True, use_tt=True` + **Numba `@njit`** + Zobrist Hashing + `eval_heuristic`.
- Sở hữu bộ mảng Transposition Table riêng (được xóa sạch trong `reset()` giữa các ván đấu để không rò rỉ dữ liệu giữa 2 ván khác nhau).
- Ghi nhận đầy đủ `last_stats` (`nodes`, `depth`, `time`, `score`, `cutoffs`, `tt_hits`, `tt_move_hits`).

---

### Component 5: Arena Nâng cấp & Báo cáo (`training/`, `reports/` — Thành viên 3)
#### [MODIFY] `training/arena.py`
- Đăng ký thêm `"v2"` (`V2AlphaBeta`) và `"v3"` (`V3Optimized`) vào CLI `_create_agent()`.
- Thêm tùy chọn tự động gọi `warmup()` cho bot trước khi bấm giờ trận đấu.
- Bổ sung chỉ số **Nodes/sec**, tổng **Cutoffs**, tổng **TT Hits** vào `run_match()` và `print_match_summary()`.
- Bổ sung hàm tính **Elo** (`update_elo`, `run_round_robin`) để xuất bảng xếp hạng `v0`, `v1`, `v2`, `v3`.

#### [NEW] `reports/week2.md`
Ghi nhận toàn bộ số liệu thực nghiệm Tuần 2 (bảng Ablation Study, bảng tăng tốc Numba, kết quả các cặp đấu Arena và bảng điểm Elo).

---

### Component 6: Bộ Unit Tests Tuần 2 (`tests/`)
1. **[MODIFY] `tests/test_engine.py` (TV1):** Thêm test Zobrist Hash:
   - Cùng thế cờ đi theo 2 thứ tự khác nhau → cùng `zobrist_hash`.
   - `make_move` rồi `undo_move` → khôi phục đúng `zobrist_hash` ban đầu.
   - `copy()` giữ nguyên hash, `reset()` đưa hash về `0`.
   - Đối chiếu `board.zobrist_hash == compute_zobrist_hash(board.grid, board.current_player)` sau chuỗi 30 nước ngẫu nhiên.
2. **[NEW] `tests/test_move_generator.py` (TV1):**
   - Bàn trống trả về `(7, 7)`.
   - `radius=1` và `radius=2` ở giữa bàn và ở góc (không trùng lặp, không có ô đã đánh, không vượt biên).
   - Kết quả hàm Python và `@njit` trùng khớp 100%.
3. **[NEW] `tests/test_eval_heuristic.py` (TV3):**
   - Kiểm tra nhận diện chính xác từng mẫu: `five`, `open_four`, `closed_four`, **4 đứt quãng** (`X X _ X X`, `X _ X X X`), `open_three`, **3 đứt quãng mở** (`_ X _ X X _`), chuỗi bị chặn 2 đầu = `0`, và `double_threat`.
   - Kiểm tra tính đối xứng Zero-sum khi `defense_multiplier = 1.0`.
   - Kiểm tra tính nhất quán giữa `extract_features_numba` và `evaluate_grid_numba`.
4. **[NEW] `tests/test_search_v2_v3.py` (TV2):**
   - **Test vàng (Equivalence Test):** Trên bàn nhỏ 5×5 ở độ sâu 3, điểm tốt nhất của **Alpha-Beta (`v2`)** và **Alpha-Beta + MO + TT (`v3`)** phải **bằng chính xác** điểm của Minimax thuần (chứng minh cắt tỉa và TT không làm sai thuật toán!).
   - **Test giảm node:** Trên cùng thế cờ trung cuộc 15×15 ở độ sâu 3, xác nhận `nodes(v3) < nodes(v2) < nodes(minimax)` và `tt_hits > 0`.
   - **Test chiến thuật:** `v2`/`v3` tự biết thắng ngay, chặn Mở 4 / 4 đứt quãng, chặn Mở 3 / 3 đứt quãng, tạo nước đôi thắng trong 3–4 ply, và luôn giữ nguyên bất biến `Board`.

---

## 7. Kế hoạch Kiểm thử & Nghiệm thu Tuần 2 (Verification Plan)

### Bước 1: Kiểm thử tự động toàn dự án (Automated Tests)
Chạy trong môi trường `.venv` (Python 3.12):
```powershell
.\.venv\Scripts\pytest -v
```
**Tiêu chí đạt:** 100% pass toàn bộ test Tuần 1 + Tuần 2 (`test_engine`, `test_move_generator`, `test_eval_heuristic`, `test_v1_minimax`, `test_search_v2_v3`, `test_v0_vs_v0`, `test_v1_vs_v0`, `test_arena`).

### Bước 2: Thí nghiệm Ablation Study & Speedup (Đo lường khoa học)
Chạy trên cùng 1 bộ thế cờ trung cuộc 15×15 (ví dụ 5 thế cờ mẫu cố định, cùng `depth=3` và `depth=4`):
- So sánh **số nút duyệt trung bình** giữa:
  1. Minimax thuần (`radius=2`)
  2. Alpha-Beta không sắp xếp (`v2`)
  3. Alpha-Beta + Move Ordering (`v3` tắt TT)
  4. Alpha-Beta + Move Ordering + Transposition Table (`v3` đầy đủ)
- So sánh **tốc độ (Nodes/sec)** của `v3` khi tắt `@njit` (Python thuần) vs bật `@njit` (sau warm-up).
**Tiêu chí đạt:** Số nút duyệt giảm tối thiểu **50%–85%** khi có Move Ordering + TT; tốc độ `Nodes/sec` với Numba tăng tối thiểu **10×** so với mốc ~15.000 nodes/sec Tuần 1.

### Bước 3: Giải đấu Arena đối chứng & Bảng Elo
```powershell
# 1. Đấu v2 vs v1 (20-50 ván đảo màu)
.\.venv\Scripts\python -m training.arena --agent-a v2 --agent-b v1 --games 30

# 2. Đấu v3 vs v2 (20-50 ván đảo màu)
.\.venv\Scripts\python -m training.arena --agent-a v3 --agent-b v2 --games 30

# 3. Đấu v3 vs v1 (20-50 ván đảo màu)
.\.venv\Scripts\python -m training.arena --agent-a v3 --agent-b v1 --games 30
```
**Tiêu chí đạt:**
- 0 lỗi `illegal_move` hoặc `agent_error`.
- `v2` thắng áp đảo `v1` (kỳ vọng > 80%), `v3` thắng áp đảo `v2` và `v1` (kỳ vọng > 75% trước `v2` và > 95% trước `v1`).
- Bảng điểm Elo thể hiện rõ đường cong tiến bộ: **`Elo(v0) < Elo(v1) < Elo(v2) < Elo(v3)`**.
