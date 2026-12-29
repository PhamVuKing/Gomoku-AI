from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from ai.eval_heuristic import (
    FEATURE_NAMES,
    IDX_CENTER,
    IDX_CLOSED_FOUR,
    IDX_CLOSED_THREE,
    IDX_CLOSED_TWO,
    IDX_DOUBLE_THREAT,
    IDX_FIVE,
    IDX_OPEN_FOUR,
    IDX_OPEN_THREE,
    IDX_OPEN_TWO,
    NUM_FEATURES,
    evaluate_board,
    evaluate_grid_numba,
    extract_features_numba,
    load_weights,
    warmup_eval,
)


# =============================================================================
# HÀM TIỆN ÍCH DỰNG THẾ CỜ TRỰC QUAN
# =============================================================================

_CHAR_TO_VAL: dict[str, int] = {"_": 0, "X": 1, "O": 2}

FOUR_AXES = [
    pytest.param((7, 3, 0, 1), id="horizontal"),
    pytest.param((3, 7, 1, 0), id="vertical"),
    pytest.param((3, 3, 1, 1), id="main_diag"),
    pytest.param((3, 11, 1, -1), id="anti_diag"),
]


def make_grid(size: int = 15) -> np.ndarray:
    """Tạo bàn cờ trống kiểu int8 đúng chuẩn tầng Kernel Numba."""
    return np.zeros((size, size), dtype=np.int8)


def place_pattern(
    grid: np.ndarray,
    start_r: int,
    start_c: int,
    dr: int,
    dc: int,
    pattern: str,
) -> np.ndarray:
    """Đặt chuỗi ký tự ('_', 'X', 'O') lên lưới theo trục (dr, dc)."""
    for step, ch in enumerate(pattern):
        r = start_r + step * dr
        c = start_c + step * dc
        grid[r, c] = _CHAR_TO_VAL[ch]
    return grid


# =============================================================================
# NHÓM 1: MẪU LIỀN KỀ, CHUỖI CHẾT & BẪY BIÊN TRÊN CẢ 4 TRỤC
# =============================================================================

@pytest.mark.parametrize("axis", FOUR_AXES)
@pytest.mark.parametrize(
    "pattern, expected_idx",
    [
        ("XXXXX", IDX_FIVE),
        ("XXXXXX", IDX_FIVE),           # Free-style Gomoku: >= 5 quân vẫn là five
        ("_XXXX_", IDX_OPEN_FOUR),
        ("OXXXX_", IDX_CLOSED_FOUR),
        ("_XXXXO", IDX_CLOSED_FOUR),
        ("_XXX_", IDX_OPEN_THREE),
        ("OXXX_", IDX_CLOSED_THREE),
        ("_XXXO", IDX_CLOSED_THREE),
        ("O_XXX_O", IDX_CLOSED_THREE),  # Bẫy seg_len == 5: không thể biến thành Mở 4
        ("_XX_", IDX_OPEN_TWO),
        ("OXX_", IDX_CLOSED_TWO),
        ("_XXO", IDX_CLOSED_TWO),
        ("O_XX__O", IDX_CLOSED_TWO),    # Bẫy seg_len == 5 cho chuỗi 2
    ],
)
def test_contiguous_patterns_all_axes(
    axis: tuple[int, int, int, int],
    pattern: str,
    expected_idx: int,
) -> None:
    """Kiểm tra nhận diện chính xác từng mẫu liền kề trên đủ 4 trục và không đếm trùng."""
    start_r, start_c, dr, dc = axis
    grid = place_pattern(make_grid(), start_r, start_c, dr, dc, pattern)

    features = extract_features_numba(grid, root_player=1, defense_multiplier=1.0)
    expected = np.zeros(8, dtype=np.float64)
    expected[expected_idx] = 1.0

    np.testing.assert_array_equal(features[:8], expected)


@pytest.mark.parametrize("axis", FOUR_AXES)
@pytest.mark.parametrize("dead_pattern", ["OXXXXO", "OXXXO", "OXXO", "OX_XXO", "O_XX_O"])
def test_dead_patterns_score_zero(
    axis: tuple[int, int, int, int],
    dead_pattern: str,
) -> None:
    """Chuỗi bị chặn 2 đầu (đoạn sống < 5 ô) bắt buộc cho mọi đặc trưng mẫu bằng 0."""
    start_r, start_c, dr, dc = axis
    grid = place_pattern(make_grid(), start_r, start_c, dr, dc, dead_pattern)

    features = extract_features_numba(grid, root_player=1, defense_multiplier=1.0)
    np.testing.assert_array_equal(features[:8], np.zeros(8, dtype=np.float64))


def test_board_edge_acts_as_blocker() -> None:
    """Mép bàn cờ (cột 0 / hàng 0) phải đóng vai trò vật cản giống quân địch."""
    grid = make_grid()
    # Đặt 4 quân X sát biên trái: | X X X X _ -> chỉ là closed_four, không phải open_four
    place_pattern(grid, 7, 0, 0, 1, "XXXX_")

    features = extract_features_numba(grid, root_player=1, defense_multiplier=1.0)
    expected = np.zeros(8, dtype=np.float64)
    expected[IDX_CLOSED_FOUR] = 1.0
    np.testing.assert_array_equal(features[:8], expected)


# =============================================================================
# NHÓM 2: MẪU ĐỨT QUÃNG 1 Ô & CHỐNG ĐẾM TRÙNG (run_used)
# =============================================================================

@pytest.mark.parametrize("axis", FOUR_AXES)
@pytest.mark.parametrize(
    "pattern, expected_idx",
    [
        ("_XX_XX_", IDX_CLOSED_FOUR),
        ("_X_XXX_", IDX_CLOSED_FOUR),   # Phải khóa cụm XXX -> không đếm thêm open_three/double_threat
        ("_XXX_X_", IDX_CLOSED_FOUR),
        ("OX_XXX_", IDX_CLOSED_FOUR),
        ("_X_XX_", IDX_OPEN_THREE),
        ("_XX_X_", IDX_OPEN_THREE),
        ("OX_XX_", IDX_CLOSED_THREE),
        ("_XX_XO", IDX_CLOSED_THREE),
        ("_X_X_", IDX_OPEN_TWO),
        ("O_X_X_O", IDX_CLOSED_TWO),
        ("OX_X__O", IDX_CLOSED_TWO),
        ("_X_X_XX_", IDX_OPEN_THREE),
        ("_XX_X_X_", IDX_OPEN_THREE),
    ],
)
def test_broken_patterns_no_double_counting(
    axis: tuple[int, int, int, int],
    pattern: str,
    expected_idx: int,
) -> None:
    """Mẫu đứt quãng 1 ô được nhận diện chính xác trên 4 trục và không kích hoạt đếm trùng."""
    start_r, start_c, dr, dc = axis
    grid = place_pattern(make_grid(), start_r, start_c, dr, dc, pattern)

    features = extract_features_numba(grid, root_player=1, defense_multiplier=1.0)
    expected = np.zeros(8, dtype=np.float64)
    expected[expected_idx] = 1.0

    np.testing.assert_array_equal(features[:8], expected)
    assert features[IDX_DOUBLE_THREAT] == 0.0


# =============================================================================
# NHÓM 3: NƯỚC ĐÔI (DOUBLE THREAT / FORK)
# =============================================================================

def test_double_threat_two_open_threes_separate() -> None:
    """Hai Mở 3 độc lập ở hai vùng xa nhau phải kích hoạt double_threat = 1.0."""
    grid = make_grid()
    place_pattern(grid, 3, 3, 0, 1, "_XXX_")
    place_pattern(grid, 11, 9, 0, 1, "_XXX_")

    features = extract_features_numba(grid, root_player=1, defense_multiplier=1.0)
    assert features[IDX_OPEN_THREE] == 2.0
    assert features[IDX_DOUBLE_THREAT] == 1.0


def test_double_threat_intersecting_cross_fork() -> None:
    """Thế nước đôi 3-3 cắt nhau hình chữ thập tại tâm (7, 7) phải kích hoạt double_threat."""
    grid = make_grid()
    place_pattern(grid, 7, 6, 0, 1, "XXX")
    place_pattern(grid, 6, 7, 1, 0, "XXX")

    features = extract_features_numba(grid, root_player=1, defense_multiplier=1.0)
    assert features[IDX_OPEN_THREE] == 2.0
    assert features[IDX_DOUBLE_THREAT] == 1.0


def test_double_threat_same_line_double_broken_four() -> None:
    """Thế X _ X X X _ X trên cùng 1 hàng có 2 khe thắng độc lập -> 2 closed_four + double_threat."""
    grid = make_grid()
    place_pattern(grid, 7, 4, 0, 1, "X_XXX_X")

    features = extract_features_numba(grid, root_player=1, defense_multiplier=1.0)
    assert features[IDX_CLOSED_FOUR] == 2.0
    assert features[IDX_DOUBLE_THREAT] == 1.0


def test_no_double_threat_when_only_one_major_threat() -> None:
    """1 Mở 3 + 1 Chặn 3 không phải nước đôi (closed_three không phải đe dọa lớn)."""
    grid = make_grid()
    place_pattern(grid, 3, 3, 0, 1, "_XXX_")
    place_pattern(grid, 11, 9, 0, 1, "OXXX_")

    features = extract_features_numba(grid, root_player=1, defense_multiplier=1.0)
    assert features[IDX_OPEN_THREE] == 1.0
    assert features[IDX_CLOSED_THREE] == 1.0
    assert features[IDX_DOUBLE_THREAT] == 0.0


# =============================================================================
# NHÓM 4: ĐỐI XỨNG ZERO-SUM, PHÒNG THỦ BẤT ĐỐI XỨNG & NHẤT QUÁN FEATURE-SCORE
# =============================================================================

def test_zero_sum_symmetry_and_feature_score_consistency() -> None:
    """
    Kiểm chứng 3 bất biến toán học trên 20 bàn cờ ngẫu nhiên trung cuộc:
    1) Với defense_multiplier = 1.0: phi(P1) == -phi(P2) và V(P1) == -V(P2).
    2) Đổi màu quân (1 <-> 2) thì V(swapped, P1) == V(orig, P2).
    3) evaluate_grid_numba khớp tuyệt đối với np.dot(extract_features_numba, weights).
    """
    rng = np.random.default_rng(2026)
    weights_arr, default_dm = load_weights()

    for _ in range(20):
        grid = make_grid()
        num_stones = int(rng.integers(10, 45))
        flat_indices = rng.choice(15 * 15, size=num_stones, replace=False)
        for turn, flat_idx in enumerate(flat_indices):
            r, c = divmod(int(flat_idx), 15)
            grid[r, c] = 1 if turn % 2 == 0 else 2

        # 1. Đối xứng Zero-sum khi defense_multiplier = 1.0
        f_p1 = extract_features_numba(grid, 1, 1.0)
        f_p2 = extract_features_numba(grid, 2, 1.0)
        np.testing.assert_allclose(f_p1, -f_p2, atol=1e-9)

        s_p1 = evaluate_grid_numba(grid, 1, weights_arr, 1.0)
        s_p2 = evaluate_grid_numba(grid, 2, weights_arr, 1.0)
        assert math.isclose(s_p1, -s_p2, abs_tol=1e-9)

        # 2. Đổi màu quân 1 <-> 2
        swapped = np.where(grid == 1, 2, np.where(grid == 2, 1, 0)).astype(np.int8)
        s_swapped_p1 = evaluate_grid_numba(swapped, 1, weights_arr, default_dm)
        s_orig_p2 = evaluate_grid_numba(grid, 2, weights_arr, default_dm)
        assert math.isclose(s_swapped_p1, s_orig_p2, abs_tol=1e-9)

        # 3. Nhất quán Feature-Score ở cả defense_multiplier = 1.0 và mặc định (1.15)
        for dm in (1.0, default_dm):
            for player in (1, 2):
                feats = extract_features_numba(grid, player, dm)
                score = evaluate_grid_numba(grid, player, weights_arr, dm)
                expected_score = float(np.dot(feats, weights_arr))
                assert math.isclose(score, expected_score, rel_tol=1e-9, abs_tol=1e-9)


def test_defense_multiplier_asymmetry_and_symmetric_exceptions() -> None:
    """
    Khi defense_multiplier = 1.15:
    - Hai Mở 3 đối xứng hoàn toàn -> điểm âm (phạt mối đe dọa đối thủ nặng hơn).
    - Riêng center_control và five giữ nguyên đối xứng 1:1.
    """
    weights_arr, dm = load_weights()
    assert dm > 1.0

    # 1. Hai Mở 3 đối xứng nhau qua hàng giữa (hàng 2 và hàng 12, cùng cột 6..8)
    grid = make_grid()
    place_pattern(grid, 2, 6, 0, 1, "XXX")
    place_pattern(grid, 12, 6, 0, 1, "OOO")

    feats = extract_features_numba(grid, root_player=1, defense_multiplier=dm)
    assert math.isclose(feats[IDX_CENTER], 0.0, abs_tol=1e-9)
    assert math.isclose(feats[IDX_OPEN_THREE], 1.0 - dm, abs_tol=1e-9)

    score = evaluate_grid_numba(grid, root_player=1, weights_arr=weights_arr, defense_multiplier=dm)
    assert score < 0.0

    # 2. Hai chuỗi 5 đối xứng -> IDX_FIVE phải giữ đối xứng 1:1 (bằng 0.0)
    grid_five = make_grid()
    place_pattern(grid_five, 1, 5, 0, 1, "XXXXX")
    place_pattern(grid_five, 13, 5, 0, 1, "OOOOO")

    feats_five = extract_features_numba(grid_five, root_player=1, defense_multiplier=dm)
    assert math.isclose(feats_five[IDX_FIVE], 0.0, abs_tol=1e-9)
    assert math.isclose(feats_five[IDX_CENTER], 0.0, abs_tol=1e-9)


# =============================================================================
# NHÓM 5: TỔNG QUÁT BÀN 5x5 (EQUIVALENCE TEST) & 4 ĐƯỜNG CHÉO NGẮN NHẤT Ở BIÊN
# =============================================================================

@pytest.mark.parametrize(
    "start_r, start_c, dr, dc, pattern, expected_idx",
    [
        (2, 0, 0, 1, "XXXXX", IDX_FIVE),
        (0, 2, 1, 0, "X_XXX", IDX_CLOSED_FOUR),
        (0, 0, 1, 1, "XXXXX", IDX_FIVE),
        (0, 4, 1, -1, "XX_XX", IDX_CLOSED_FOUR),
    ],
)
def test_small_5x5_board_support(
    start_r: int,
    start_c: int,
    dr: int,
    dc: int,
    pattern: str,
    expected_idx: int,
) -> None:
    """Đảm bảo chạy sạch trên lưới 5x5 phục vụ Equivalence Test của Thành viên 2."""
    grid = place_pattern(make_grid(size=5), start_r, start_c, dr, dc, pattern)
    feats = extract_features_numba(grid, root_player=1, defense_multiplier=1.0)
    assert feats[expected_idx] == 1.0


@pytest.mark.parametrize(
    "start_r, start_c, dr, dc",
    [
        pytest.param(0, 10, 1, 1, id="main_diag_top_right_len5"),
        pytest.param(10, 0, 1, 1, id="main_diag_bottom_left_len5"),
        pytest.param(0, 4, 1, -1, id="anti_diag_top_left_len5"),
        pytest.param(10, 14, 1, -1, id="anti_diag_bottom_right_len5"),
    ],
)
def test_shortest_corner_diagonals_length_5(
    start_r: int,
    start_c: int,
    dr: int,
    dc: int,
) -> None:
    """Kiểm tra 4 đường chéo ngắn nhất (độ dài đúng 5) ở 4 góc bàn 15x15 không bị bỏ sót."""
    grid = place_pattern(make_grid(size=15), start_r, start_c, dr, dc, "XXXXX")
    feats = extract_features_numba(grid, root_player=1, defense_multiplier=1.0)

    expected = np.zeros(8, dtype=np.float64)
    expected[IDX_FIVE] = 1.0
    np.testing.assert_array_equal(feats[:8], expected)


# =============================================================================
# NHÓM 6: CONTRACT 3, NẠP CONFIG & TẦNG WRAPPER PYTHON
# =============================================================================

def test_contract3_weights_hierarchy_and_format() -> None:
    """Xác minh Contract 3: đủ 9 đặc trưng, đúng kiểu float64 và đúng thang phân tầng."""
    assert len(FEATURE_NAMES) == NUM_FEATURES == 9

    weights_arr, dm = load_weights("configs/weights.json")
    assert weights_arr.shape == (NUM_FEATURES,)
    assert weights_arr.dtype == np.float64
    assert dm > 0.0

    # Quy tắc vàng phân tầng trọng số theo kế hoạch Tuần 2
    assert 5.0 * weights_arr[IDX_OPEN_TWO] < weights_arr[IDX_OPEN_THREE]
    assert 3.0 * weights_arr[IDX_OPEN_THREE] < weights_arr[IDX_OPEN_FOUR]
    assert 5.0 * weights_arr[IDX_OPEN_FOUR] < weights_arr[IDX_FIVE]


def test_load_weights_errors(tmp_path) -> None:
    """Báo lỗi tường minh khi file không tồn tại hoặc thiếu khóa Contract 3."""
    with pytest.raises(FileNotFoundError):
        load_weights(tmp_path / "does_not_exist.json")

    broken_json = tmp_path / "broken_weights.json"
    broken_json.write_text(
        json.dumps({"defense_multiplier": 1.1, "weights": {"five": 1000.0}}),
        encoding="utf-8",
    )
    with pytest.raises(KeyError):
        load_weights(broken_json)


def test_evaluate_board_wrapper_and_warmup() -> None:
    """Wrapper evaluate_board khớp tầng Kernel @njit và warmup_eval() chạy an toàn."""
    warmup_eval()

    grid = place_pattern(make_grid(), 7, 5, 0, 1, "_XXXX_")
    mock_board = SimpleNamespace(grid=grid)

    weights_arr, dm = load_weights()
    expected = evaluate_grid_numba(grid, 1, weights_arr, dm)

    # Gọi dùng cache mặc định
    score_default = evaluate_board(mock_board, 1)
    assert math.isclose(score_default, expected, rel_tol=1e-9, abs_tol=1e-9)

    # Gọi ghi đè riêng defense_multiplier = 1.0 nhưng vẫn giữ trọng số mặc định
    score_sym_p1 = evaluate_board(mock_board, 1, defense_multiplier=1.0)
    score_sym_p2 = evaluate_board(mock_board, 2, defense_multiplier=1.0)
    assert math.isclose(score_sym_p1, -score_sym_p2, abs_tol=1e-9)


def test_mirror_and_transpose_symmetry() -> None:
    rng = np.random.default_rng(2026)
    weights_arr, dm = load_weights()

    for pat_a, pat_b in [("_X_X_XX_", "_XX_X_X_"), ("OXX_X_XX_", "_XX_X_XXO"), ("OX_X_X_", "_X_X_XO")]:
        ga = place_pattern(make_grid(), 7, 3, 0, 1, pat_a)
        gb = place_pattern(make_grid(), 7, 3, 0, 1, pat_b)
        np.testing.assert_allclose(
            extract_features_numba(ga, 1, 1.0)[:8],
            extract_features_numba(gb, 1, 1.0)[:8],
            atol=1e-9,
        )

    for _ in range(20):
        grid = make_grid()
        num_stones = int(rng.integers(10, 45))
        flat_indices = rng.choice(15 * 15, size=num_stones, replace=False)
        for turn, flat_idx in enumerate(flat_indices):
            r, c = divmod(int(flat_idx), 15)
            grid[r, c] = 1 if turn % 2 == 0 else 2

        base_feats = extract_features_numba(grid, 1, dm)
        base_score = evaluate_grid_numba(grid, 1, weights_arr, dm)
        for transformed in (np.fliplr(grid).copy(), np.flipud(grid).copy(), grid.T.copy()):
            np.testing.assert_allclose(extract_features_numba(transformed, 1, dm), base_feats, atol=1e-9)
            assert math.isclose(evaluate_grid_numba(transformed, 1, weights_arr, dm), base_score, abs_tol=1e-9)


def test_public_functions_have_docstrings() -> None:
    for fn in (extract_features_numba, evaluate_grid_numba, load_weights, evaluate_board, warmup_eval):
        assert fn.__doc__ is not None and fn.__doc__.strip() != ""