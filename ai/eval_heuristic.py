from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numba import njit

if TYPE_CHECKING:
    from engine.board import Board


# Các hằng số thuộc tính

FEATURE_NAMES: tuple[str, ...] = (
    "five",            # 0: >= 5 quân liên tiếp (thắng tuyệt đối)
    "open_four",       # 1: _ X X X X _ (mở 2 đầu -> chắc thắng lượt sau)
    "closed_four",     # 2: O X X X X _ hoặc 4 đứt quãng (X X _ X X, X _ X X X)
    "open_three",      # 3: _ X X X _ hoặc 3 đứt quãng mở (_ X _ X X _) -> Sẽ mở ra open four
    "closed_three",    # 4: O X X X _ (chặn 1 đầu) hoặc O X _ X X _ -> Sẽ mở ra close four
    "open_two",        # 5: _ X X _ hoặc _ X _ X _ -> Sẽ mở ra open three
    "closed_two",      # 6: O X X _ -> Sẽ mở ra close three
    "double_threat",   # 7: Có >= 2 đe dọa lớn đồng thời (open_four, closed_four, open_three)
    "center_control",  # 8: Tổng điểm kiểm soát gần trung tâm bàn cờ
)

# Bộ chỉ số truy cập 

IDX_FIVE: int = 0
IDX_OPEN_FOUR: int = 1
IDX_CLOSED_FOUR: int = 2
IDX_OPEN_THREE: int = 3
IDX_CLOSED_THREE: int = 4
IDX_OPEN_TWO: int = 5
IDX_CLOSED_TWO: int = 6
IDX_DOUBLE_THREAT: int = 7
IDX_CENTER: int = 8
NUM_FEATURES: int = 9

# Bộ đệm mặc định để Wrapper evaluate_board không phải đọc lại file JSON từ ổ đĩa mỗi lượt
_DEFAULT_WEIGHTS_CACHE: tuple[np.ndarray, float] | None = None


# =============================================================================
# TẦNG KERNEL NUMBA (@njit) — CHỈ DÙNG MẢNG NUMPY & SỐ CƠ BẢN
# =============================================================================

@njit(cache=True)
def _scan_line_for_player(
    line: np.ndarray,
    length: int,
    player: int,
    counts: np.ndarray,
    run_starts: np.ndarray,
    run_ends: np.ndarray,
    run_lens: np.ndarray,
    run_used: np.ndarray,
) -> None:
    """
    Phân tích 1 đường thẳng 1D (độ dài `length`) cho người chơi `player`
    và cộng dồn số lượng mẫu tìm được trực tiếp vào mảng `counts` (float64[9]).

    Các mảng `run_*` là bộ đệm tái sử dụng được cấp phát 1 lần ở hàm gọi
    để tránh cấp phát bộ nhớ động bên trong vòng lặp nóng.
    """
    opp = 2 if player == 1 else 1
    i = 0

    # Duyệt TÌM từng đoạn trong 1 hàng (bị chặn 2 bên ở opp hoặc đầu hàng hay cuối hàng) 
    
    while i < length:
        if line[i] == opp:
            i += 1
            continue

        seg_start = i
        while i < length and line[i] != opp:
            i += 1
        seg_end = i
        seg_len = seg_end - seg_start

        if seg_len < 5:
            continue

        # Chạy duyệt từng đoạn (seg)

        num_runs = 0   # Số chỉ của đoạn đó trong các mảng lưu run_*
        j = seg_start
        while j < seg_end:
            if line[j] == player:
                r_start = j
                while j < seg_end and line[j] == player:
                    j += 1
                r_end = j - 1

                run_starts[num_runs] = r_start
                run_ends[num_runs] = r_end
                run_lens[num_runs] = r_end - r_start + 1
                run_used[num_runs] = 0   # Kiểm thử đoạn này đã được tiêu thụ bởi 2 đoạn cách nhau 1 ô trống chưa 
                                         # Ở phần này là đoạn đầu tiên tìm được với i mới nên chắc chắn chưa 

                num_runs += 1

            else:
                j += 1

        if num_runs == 0:   # num_runs = 0 khi không có quân player nào trong seg
            continue

        # Duyệt các runs cách nhau đúng 1 ô trống
        forward = True
        lo = seg_start
        hi = seg_end - 1
        while lo < hi:
            if line[lo] != line[hi]:
                forward = line[lo] < line[hi]
                break
            lo += 1
            hi -= 1

        k_start = 0 if forward else num_runs - 2
        k_stop = num_runs - 1 if forward else -1
        k_step = 1 if forward else -1

        for k in range(k_start, k_stop, k_step):
            if run_starts[k + 1] - run_ends[k] != 2:
                continue

            len1 = run_lens[k]
            len2 = run_lens[k + 1]

            if len1 >= 4 or len2 >= 4:   # Nếu 1 trong 2 runs đã là 4 thì không cần phải ghép ngắt quãng với run khác
                continue

            if len1 + len2 >= 4:
                counts[IDX_CLOSED_FOUR] += 1.0
                run_used[k] = 1
                run_used[k + 1] = 1

        for k in range(k_start, k_stop, k_step):
            if run_starts[k + 1] - run_ends[k] != 2:
                continue
            if run_used[k] != 0 or run_used[k + 1] != 0:
                continue

            if run_lens[k] + run_lens[k + 1] == 3:
                left_open = 1 if run_starts[k] > seg_start else 0
                right_open = 1 if run_ends[k + 1] < seg_end - 1 else 0
                if left_open + right_open == 2:
                    counts[IDX_OPEN_THREE] += 1.0
                    run_used[k] = 1
                    run_used[k + 1] = 1

        for k in range(k_start, k_stop, k_step):
            if run_starts[k + 1] - run_ends[k] != 2:
                continue
            if run_used[k] != 0 or run_used[k + 1] != 0:
                continue

            if run_lens[k] + run_lens[k + 1] == 3:
                left_open = 1 if run_starts[k] > seg_start else 0
                right_open = 1 if run_ends[k + 1] < seg_end - 1 else 0
                if left_open + right_open == 1:
                    counts[IDX_CLOSED_THREE] += 1.0
                    run_used[k] = 1
                    run_used[k + 1] = 1

        for k in range(k_start, k_stop, k_step):
            if run_starts[k + 1] - run_ends[k] != 2:
                continue
            if run_used[k] != 0 or run_used[k + 1] != 0:
                continue

            if run_lens[k] + run_lens[k + 1] == 2:
                left_open = 1 if run_starts[k] > seg_start else 0
                right_open = 1 if run_ends[k + 1] < seg_end - 1 else 0
                if left_open + right_open == 2 and seg_len >= 6:
                    counts[IDX_OPEN_TWO] += 1.0
                    run_used[k] = 1
                    run_used[k + 1] = 1

        for k in range(k_start, k_stop, k_step):
            if run_starts[k + 1] - run_ends[k] != 2:
                continue
            if run_used[k] != 0 or run_used[k + 1] != 0:
                continue

            if run_lens[k] + run_lens[k + 1] == 2:
                left_open = 1 if run_starts[k] > seg_start else 0
                right_open = 1 if run_ends[k + 1] < seg_end - 1 else 0
                outer_open = left_open + right_open
                if outer_open == 1 or (outer_open == 2 and seg_len == 5):
                    counts[IDX_CLOSED_TWO] += 1.0
                    run_used[k] = 1
                    run_used[k + 1] = 1

        # Duyệt các run nằm rời nhau, không tham gia ghép với nhau
        for k in range(num_runs):
            if run_used[k] == 1:
                continue

            r_len = run_lens[k]
            open_ends = 0
            if run_starts[k] > seg_start: open_ends += 1
            if run_ends[k] < seg_end - 1: open_ends += 1

            if r_len >= 5:
                counts[IDX_FIVE] += 1.0

            elif r_len == 4:
                if open_ends == 2:
                    counts[IDX_OPEN_FOUR] += 1.0
                else:
                    counts[IDX_CLOSED_FOUR] += 1.0

            # *Lưu ý cho r_len == 3 và r_len == 2, phải đảm bảo điều kiện tạo ra open hoặc closed cho nước sau chứ không phải chỉ xét trống 1, 2 đầu

            elif r_len == 3:
                if open_ends == 2 and seg_len >= 6:
                    counts[IDX_OPEN_THREE] += 1.0
                elif open_ends == 1 or (open_ends == 2 and seg_len == 5):
                    counts[IDX_CLOSED_THREE] += 1.0

            elif r_len == 2:
                if open_ends == 2 and seg_len >= 6:
                    counts[IDX_OPEN_TWO] += 1.0
                elif open_ends == 1 or (open_ends == 2 and seg_len == 5):
                    counts[IDX_CLOSED_TWO] += 1.0

    return

@njit(cache=True)
def _process_buffer(
    line_buf: np.ndarray,
    length: int,
    cnt_me: int,
    cnt_opp: int,
    root_player: int,
    opp_player: int,
    my_counts: np.ndarray,
    opp_counts: np.ndarray,
    run_starts: np.ndarray,
    run_ends: np.ndarray,
    run_lens: np.ndarray,
    run_used: np.ndarray,
) -> None:
    """Hàm phụ gọn để kích hoạt Early Exit (chỉ quét nếu đường đó có >= 2 quân cùng màu)."""
    if cnt_me >= 2:
        _scan_line_for_player(
            line_buf, length, root_player, my_counts,
            run_starts, run_ends, run_lens, run_used,
        )
    if cnt_opp >= 2:
        _scan_line_for_player(
            line_buf, length, opp_player, opp_counts,
            run_starts, run_ends, run_lens, run_used,
        )

@njit(cache=True)
def extract_features_numba(
    grid: np.ndarray,
    root_player: int,
    defense_multiplier: float = 1.15,
) -> np.ndarray:
    """
    Trích xuất vector đặc trưng tuyến tính độ dài 9 (dtype=np.float64) từ bàn cờ 2D `grid`.
    Hỗ trợ tổng quát mọi kích thước `size >= 5` (15x15 chuẩn và 5x5 cho Equivalence Test).
    """
    size = grid.shape[0]
    opp_player = 2 if root_player == 1 else 1

    my_counts = np.zeros(NUM_FEATURES, dtype=np.float64)
    opp_counts = np.zeros(NUM_FEATURES, dtype=np.float64)

    # Cấp phát 1 lần các mảng đệm dùng chung cho cả 72 đường thẳng (tối ưu tốc độ @njit)
    line_buf = np.empty(size, dtype=np.int8)
    run_starts = np.empty(size, dtype=np.int32)
    run_ends = np.empty(size, dtype=np.int32)
    run_lens = np.empty(size, dtype=np.int32)
    run_used = np.empty(size, dtype=np.int8)

    # Quét lần lượt 4 trục
    center = (size - 1) / 2.0
    max_dist = float(size - 1)

    # Trục ngang
    for r in range(size):
        cnt_me = 0
        cnt_opp = 0

        for c in range(size):
            val = grid[r, c]
            line_buf[c] = val

            if val == root_player:
                cnt_me += 1
                my_counts[IDX_CENTER] += max_dist - (abs(r - center) + abs(c - center))
            elif val == opp_player:
                cnt_opp += 1
                opp_counts[IDX_CENTER] += max_dist - (abs(r - center) + abs(c - center))

        _process_buffer(
            line_buf,
            size,
            cnt_me,
            cnt_opp,
            root_player,
            opp_player,
            my_counts,
            opp_counts,
            run_starts,
            run_ends,
            run_lens,
            run_used
        )

    # Trục dọc
    for c in range(size):
        cnt_me = 0
        cnt_opp = 0

        for r in range(size):
            val = grid[r, c]
            line_buf[r] = val

            if val == root_player:
                cnt_me += 1
            elif val == opp_player:
                cnt_opp += 1

        _process_buffer(
            line_buf,
            size,
            cnt_me,
            cnt_opp,
            root_player,
            opp_player,
            my_counts,
            opp_counts,
            run_starts,
            run_ends,
            run_lens,
            run_used
        )

    # Trục chéo chính
    direct1 = (1, 1)
    for start_c in range(size - 4):
        cnt_me = 0
        cnt_opp = 0
        r, c = 0, start_c
        k = 0
        while c < size:
            val = grid[r, c]
            line_buf[k] = val

            if val == root_player:
                cnt_me += 1
            elif val == opp_player:
                cnt_opp += 1

            r += direct1[0]
            c += direct1[1]
            k += 1

        _process_buffer(
            line_buf,
            k,
            cnt_me,
            cnt_opp,
            root_player,
            opp_player,
            my_counts,
            opp_counts,
            run_starts,
            run_ends,
            run_lens,
            run_used
        )

    for start_r in range(1, size - 4):
        cnt_me = 0
        cnt_opp = 0
        r, c = start_r, 0
        k = 0
        while r < size:
            val = grid[r, c]
            line_buf[k] = val

            if val == root_player:
                cnt_me += 1
            elif val == opp_player:
                cnt_opp += 1

            r += direct1[0]
            c += direct1[1]
            k += 1

        _process_buffer(
            line_buf,
            k,
            cnt_me,
            cnt_opp,
            root_player,
            opp_player,
            my_counts,
            opp_counts,
            run_starts,
            run_ends,
            run_lens,
            run_used
        )

    # Trục chéo phụ
    direct2 = (1, -1)

    for start_c in range(size - 1, 3, -1):
        cnt_me = 0
        cnt_opp = 0
        r, c = 0, start_c
        k = 0
        while c >= 0:
            val = grid[r, c]
            line_buf[k] = val

            if val == root_player:
                cnt_me += 1
            elif val == opp_player:
                cnt_opp += 1

            r += direct2[0]
            c += direct2[1]
            k += 1

        _process_buffer(
            line_buf, k, cnt_me, cnt_opp,
            root_player, opp_player,
            my_counts, opp_counts,
            run_starts, run_ends, run_lens, run_used,
        )

    for start_r in range(1, size - 4):
        cnt_me = 0
        cnt_opp = 0
        r, c = start_r, size - 1
        k = 0
        while r < size:
            val = grid[r, c]
            line_buf[k] = val

            if val == root_player:
                cnt_me += 1
            elif val == opp_player:
                cnt_opp += 1

            r += direct2[0]
            c += direct2[1]
            k += 1

        _process_buffer(
            line_buf, k, cnt_me, cnt_opp,
            root_player, opp_player,
            my_counts, opp_counts,
            run_starts, run_ends, run_lens, run_used,
        )
    
    # Tính `double_threat` sau khi đã tổng hợp đủ 72 đường
    my_threats = my_counts[IDX_OPEN_FOUR] + my_counts[IDX_CLOSED_FOUR] + my_counts[IDX_OPEN_THREE]
    if my_threats >= 2.0:
        my_counts[IDX_DOUBLE_THREAT] = 1.0

    opp_threats = opp_counts[IDX_OPEN_FOUR] + opp_counts[IDX_CLOSED_FOUR] + opp_counts[IDX_OPEN_THREE]
    if opp_threats >= 2.0:
        opp_counts[IDX_DOUBLE_THREAT] = 1.0


    # Ghép vector hiệu features bám sát lý thuyết minimax
    features = np.zeros(NUM_FEATURES, dtype=np.float64)
    for idx in range(NUM_FEATURES):
        if idx == IDX_FIVE or idx == IDX_CENTER:
            features[idx] = my_counts[idx] - opp_counts[idx]
        else:
            features[idx] = my_counts[idx] - defense_multiplier * opp_counts[idx]

    return features

@njit(cache=True)
def evaluate_grid_numba(
    grid: np.ndarray,
    root_player: int,
    weights_arr: np.ndarray,
    defense_multiplier: float = 1.15,
) -> float:
    """
    Tính điểm thế cờ tuyến tính: V(s) = w · phi(s).
    Đây là hàm lõi được Thành viên 2 gọi trực tiếp tại nút lá của search_alphabeta.py.
    """
    features = extract_features_numba(grid, root_player, defense_multiplier)

    total = 0.0
    for i in range(NUM_FEATURES):
        total += features[i] * weights_arr[i]

    return total


# =============================================================================
# TẦNG WRAPPER PYTHON — NẠP CONFIG, GIAO TIẾP BOARD & WARM-UP JIT
# =============================================================================
def load_weights(path: str | Path = "configs/weights.json") -> tuple[np.ndarray, float]:
    """
    Đọc trọng số và defense_multiplier từ file JSON, chuyển sang mảng float64[9]
    theo đúng thứ tự Contract 3 (`FEATURE_NAMES`).
    """
    file_path = Path(path)
    if not file_path.exists() and not file_path.is_absolute():
        # Fallback: tìm tương đối theo thư mục gốc dự án (cha của thư mục ai/)
        project_root = Path(__file__).resolve().parent.parent
        candidate_path = project_root / file_path
        if candidate_path.exists():
            file_path = candidate_path

    if not file_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file trọng số: {file_path}")

    with file_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if "weights" not in data or not isinstance(data["weights"], dict):
        raise ValueError(f"File '{file_path}' thiếu khóa 'weights' dạng từ điển hợp lệ.")

    weights_dict = data["weights"]
    missing_keys = [name for name in FEATURE_NAMES if name not in weights_dict]
    if missing_keys:
        raise KeyError(
            f"File '{file_path}' thiếu các đặc trưng theo Contract 3: {missing_keys}"
        )

    defense_multiplier = float(data.get("defense_multiplier", 1.15))
    weights_arr = np.array(
        [float(weights_dict[name]) for name in FEATURE_NAMES],
        dtype=np.float64,
    )
    return weights_arr, defense_multiplier


def evaluate_board(
    board: Board,
    root_player: int,
    weights_arr: np.ndarray | None = None,
    defense_multiplier: float | None = None,
) -> float:
    """Wrapper Python tiện lợi nhận đối tượng `Board` và gọi xuống tầng Kernel @njit."""
    global _DEFAULT_WEIGHTS_CACHE

    if weights_arr is None or defense_multiplier is None:
        if _DEFAULT_WEIGHTS_CACHE is None:
            _DEFAULT_WEIGHTS_CACHE = load_weights()

        default_weights, default_defense = _DEFAULT_WEIGHTS_CACHE

        if weights_arr is None:
            weights_arr = default_weights
        if defense_multiplier is None:
            defense_multiplier = default_defense

    grid = np.asarray(board.grid, dtype=np.int8)
    weights = np.asarray(weights_arr, dtype=np.float64)
    return float(evaluate_grid_numba(grid, root_player, weights, float(defense_multiplier)))


def warmup_eval() -> None:
    """
    Kích hoạt biên dịch mã máy LLVM cho các hàm @njit trên 1 bàn trống giả lập.
    Arena và bot nên gọi hàm này 1 lần trước khi bắt đầu bấm giờ benchmark.
    """
    dummy_grid = np.zeros((15, 15), dtype=np.int8)
    dummy_weights = np.ones(NUM_FEATURES, dtype=np.float64)
    evaluate_grid_numba(dummy_grid, 1, dummy_weights, 1.15)