from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING

import pytest

from ai.base_agent import BaseAgent
from ai.bots.v0_random import V0Random
from engine.board import BLACK, WHITE
from training import arena
from training.arena import play_game, run_match

if TYPE_CHECKING:
    from engine.board import Board


# =============================================================================
# HELPER: BOT GIẢ LẬP CÓ KIỂM SOÁT TELEMETRY (CONTRACT 4) & WARM-UP
# =============================================================================

class MockTelemetryAgent(BaseAgent):
    """
    Bot giả lập siêu nhẹ phục vụ kiểm thử Arena:
    - Chơi theo chiến thuật tất định (weak / line / blocker) để ván kết thúc trong 9-12 nước.
    - Ghi cố định các chỉ số Contract 4 (nodes, cutoffs, tt_hits, tt_move_hits) mỗi nước đi.
    - Có phương thức warmup() kèm cờ kiểm tra reset() và độ trễ tùy chọn.
    """

    def __init__(
        self,
        name: str,
        *,
        strategy: str = "line",
        target_row: int = 1,
        block_row: int | None = None,
        nodes_per_move: int = 100,
        cutoffs_per_move: int = 25,
        tt_hits_per_move: int = 10,
        tt_move_hits_per_move: int = 4,
        depth: int = 4,
        warmup_delay: float = 0.0,
    ) -> None:
        super().__init__(name=name)
        self.strategy = strategy
        self.target_row = target_row
        self.block_row = block_row
        self.nodes_per_move = nodes_per_move
        self.cutoffs_per_move = cutoffs_per_move
        self.tt_hits_per_move = tt_hits_per_move
        self.tt_move_hits_per_move = tt_move_hits_per_move
        self.depth = depth
        self.warmup_delay = warmup_delay

        self.warmup_calls: int = 0
        self.reset_calls: int = 0
        self.dirty_after_warmup: bool = False

    def warmup(self) -> None:
        self.warmup_calls += 1
        self.dirty_after_warmup = True
        if self.warmup_delay > 0.0:
            time.sleep(self.warmup_delay)

    def reset(self) -> None:
        super().reset()
        self.reset_calls += 1
        self.dirty_after_warmup = False

    def _pick_move(self, board: Board) -> tuple[int, int]:
        # Chiến thuật "weak": rải quân cách ô ở hàng 0 nên không tự tạo được 5 liên tiếp sớm
        if self.strategy == "weak":
            for c in range(0, board.size, 2):
                if board.is_valid_move(self.target_row, c):
                    return (self.target_row, c)

        # Chiến thuật "blocker": ưu tiên chặn khi đối thủ sắp đủ 5 trên `block_row`, sau đó xếp hàng mình
        if self.strategy == "blocker" and self.block_row is not None:
            opp = 2 if board.current_player == 1 else 1
            if (
                int((board.grid[self.block_row, :4] == opp).sum()) == 4
                and board.is_valid_move(self.block_row, 4)
            ):
                return (self.block_row, 4)

        # Chiến thuật "line" (và nhánh tấn công của "blocker"): xếp thẳng 5 quân trên `target_row`
        for c in range(board.size):
            if board.is_valid_move(self.target_row, c):
                return (self.target_row, c)

        legal = board.get_legal_moves()
        return legal[0]

    def get_move(self, board: Board, time_limit: float = 2.0) -> tuple[int, int]:
        start = time.perf_counter()
        move = self._pick_move(board)
        elapsed = time.perf_counter() - start

        self.last_stats = {
            "nodes": self.nodes_per_move,
            "depth": self.depth,
            "time": elapsed,
            "score": 100.0,
            "cutoffs": self.cutoffs_per_move,
            "tt_hits": self.tt_hits_per_move,
            "tt_move_hits": self.tt_move_hits_per_move,
        }
        return move


# =============================================================================
# NHÓM 1: TOÁN HỌC HỆ SỐ ELO
# =============================================================================

def test_expected_score_properties() -> None:
    """Kiểm chứng xác suất kỳ vọng Elo tại hiệu 0, ±400 và tính tổng xác suất bằng 1."""
    assert math.isclose(arena.expected_score(1000.0, 1000.0), 0.5, abs_tol=1e-9)
    assert math.isclose(arena.expected_score(1400.0, 1000.0), 10.0 / 11.0, abs_tol=1e-9)
    assert math.isclose(arena.expected_score(1000.0, 1400.0), 1.0 / 11.0, abs_tol=1e-9)

    e_a = arena.expected_score(1234.5, 1111.0)
    e_b = arena.expected_score(1111.0, 1234.5)
    assert math.isclose(e_a + e_b, 1.0, abs_tol=1e-9)


@pytest.mark.parametrize(
    "r_a, r_b, score_a, expected_delta_a",
    [
        (1000.0, 1000.0, 1.0, 16.0),
        (1000.0, 1000.0, 0.5, 0.0),
        (1000.0, 1000.0, 0.0, -16.0),
        (1200.0, 1000.0, 1.0, 32.0 * (1.0 - 1.0 / (1.0 + 10.0 ** (-0.5)))),
        (1000.0, 1200.0, 1.0, 32.0 * (1.0 - 1.0 / (1.0 + 10.0 ** 0.5))),
    ],
)
def test_update_elo_accuracy_and_zero_sum(
    r_a: float,
    r_b: float,
    score_a: float,
    expected_delta_a: float,
) -> None:
    """Cập nhật Elo chính xác từng bước và luôn bảo toàn tổng điểm Zero-sum."""
    new_a, new_b = arena.update_elo(r_a, r_b, score_a, k_factor=32.0)

    assert math.isclose(new_a - r_a, expected_delta_a, abs_tol=1e-9)
    assert math.isclose(new_a + new_b, r_a + r_b, abs_tol=1e-9)


@pytest.mark.parametrize(
    "bad_score, bad_k",
    [
        (0.7, 32.0),
        (-0.5, 32.0),
        (2.0, 32.0),
        (1.0, 0.0),
        (0.5, -16.0),
    ],
)
def test_update_elo_rejects_invalid_inputs(bad_score: float, bad_k: float) -> None:
    """Chặn các giá trị score_a hoặc k_factor bất hợp lệ."""
    with pytest.raises(ValueError):
        arena.update_elo(1000.0, 1000.0, bad_score, k_factor=bad_k)


# =============================================================================
# NHÓM 2: WARM-UP & TELEMETRY CONTRACT 4 TRONG run_match
# =============================================================================

def test_run_match_warmup_and_contract4_telemetry() -> None:
    """
    Xác minh:
    - warmup() gọi đúng 1 lần, sau đó reset() ngay lập tức và không cộng độ trễ vào thinking_time.
    - cutoffs, tt_hits, tt_move_hits tích lũy chính xác cho từng bot (không lệch bên khi đảo màu).
    - nodes_per_sec tính theo nguyên tắc Tổng chia Tổng.
    """
    agent_a = MockTelemetryAgent(
        "MockA",
        strategy="line",
        target_row=1,
        nodes_per_move=100,
        cutoffs_per_move=25,
        tt_hits_per_move=10,
        tt_move_hits_per_move=4,
        depth=4,
        warmup_delay=0.05,
    )
    agent_b = MockTelemetryAgent(
        "MockB",
        strategy="line",
        target_row=13,
        nodes_per_move=60,
        cutoffs_per_move=12,
        tt_hits_per_move=3,
        tt_move_hits_per_move=1,
        depth=3,
        warmup_delay=0.05,
    )

    summary = arena.run_match(
        agent_a=agent_a,
        agent_b=agent_b,
        num_games=2,
        verbose=False,
        print_summary=False,
        warmup=True,
    )

    # 1. Kiểm tra vòng đời warm-up và reset (1 lần sau warmup + 2 lần đầu mỗi ván)
    assert agent_a.warmup_calls == 1
    assert agent_b.warmup_calls == 1
    assert agent_a.reset_calls == 3
    assert agent_b.reset_calls == 3
    assert not agent_a.dirty_after_warmup
    assert not agent_b.dirty_after_warmup

    # Độ trễ warm-up (0.05s) không được lọt vào thời gian suy nghĩ của bot
    assert summary["total_thinking_time"]["A"] < 0.05
    assert summary["total_thinking_time"]["B"] < 0.05

    # 2. Kiểm tra cộng dồn Contract 4 khớp tuyệt đối với số lượt đi thực tế
    moves_a = summary["total_ai_moves"]["A"]
    moves_b = summary["total_ai_moves"]["B"]
    assert moves_a > 0 and moves_b > 0

    assert summary["total_nodes"]["A"] == 100 * moves_a
    assert summary["total_cutoffs"]["A"] == 25 * moves_a
    assert summary["total_tt_hits"]["A"] == 10 * moves_a
    assert summary["total_tt_move_hits"]["A"] == 4 * moves_a
    assert summary["max_depth"]["A"] == 4

    assert summary["total_nodes"]["B"] == 60 * moves_b
    assert summary["total_cutoffs"]["B"] == 12 * moves_b
    assert summary["total_tt_hits"]["B"] == 3 * moves_b
    assert summary["total_tt_move_hits"]["B"] == 1 * moves_b
    assert summary["max_depth"]["B"] == 3

    # 3. Kiểm tra Nodes/sec (Tổng chia Tổng) và lịch sử điểm từng ván
    expected_nps_a = summary["total_nodes"]["A"] / summary["total_thinking_time"]["A"]
    expected_nps_b = summary["total_nodes"]["B"] / summary["total_thinking_time"]["B"]
    assert math.isclose(summary["nodes_per_sec"]["A"], expected_nps_a, rel_tol=1e-9)
    assert math.isclose(summary["nodes_per_sec"]["B"], expected_nps_b, rel_tol=1e-9)

    assert len(summary["game_scores_a"]) == 2
    assert math.isclose(
        sum(summary["game_scores_a"]),
        summary["wins_a"] + 0.5 * summary["draws"],
        abs_tol=1e-9,
    )
    assert summary["errors"] == {"A": 0, "B": 0}


def test_run_match_can_disable_warmup() -> None:
    """Khi truyền warmup=False thì không gọi warmup() của bot."""
    agent_a = MockTelemetryAgent("MockA", target_row=1)
    agent_b = MockTelemetryAgent("MockB", target_row=13)

    arena.run_match(
        agent_a=agent_a,
        agent_b=agent_b,
        num_games=2,
        verbose=False,
        print_summary=False,
        warmup=False,
    )

    assert agent_a.warmup_calls == 0
    assert agent_b.warmup_calls == 0
    assert agent_a.reset_calls == 2
    assert agent_b.reset_calls == 2


# =============================================================================
# NHÓM 3: GIẢI ĐẤU VÒNG TRÒN, NEO MỐC ELO & TỔNG HỢP LEADERBOARD
# =============================================================================

def _make_mock_factory(created: dict[str, MockTelemetryAgent]):
    """Tạo hàm giả thay thế _create_agent với 3 mức sức mạnh rõ rệt: v2 > v1 > v0."""
    specs = {
        "v0": dict(
            name="MockV0",
            strategy="weak",
            target_row=0,
            nodes_per_move=0,
            cutoffs_per_move=0,
            tt_hits_per_move=0,
            tt_move_hits_per_move=0,
            depth=0,
        ),
        "v1": dict(
            name="MockV1",
            strategy="line",
            target_row=1,
            nodes_per_move=50,
            cutoffs_per_move=10,
            tt_hits_per_move=0,
            tt_move_hits_per_move=0,
            depth=2,
        ),
        "v2": dict(
            name="MockV2",
            strategy="blocker",
            target_row=7,
            block_row=1,
            nodes_per_move=120,
            cutoffs_per_move=40,
            tt_hits_per_move=15,
            tt_move_hits_per_move=6,
            depth=4,
        ),
    }

    def _fake_create_agent(bot_key: str, *, depth=None, radius=None, seed=None) -> BaseAgent:
        key = bot_key.lower()
        agent = MockTelemetryAgent(**specs[key])
        created[key] = agent
        return agent

    return _fake_create_agent


def test_run_round_robin_elo_anchor_and_leaderboard(monkeypatch) -> None:
    """
    Kiểm thử trọn luồng run_round_robin() và print_tournament_summary():
    - Mỗi bot chỉ warm-up đúng 1 lần duy nhất cho cả giải.
    - Neo mốc v0 = 1000.0, thứ tự sức mạnh Elo(v0) < Elo(v1) < Elo(v2).
    - Đủ 3 chỉ số Contract 4 (cutoffs, tt_hits, tt_move_hits) trong leaderboard.
    """
    created: dict[str, MockTelemetryAgent] = {}
    monkeypatch.setattr(arena, "_create_agent", _make_mock_factory(created))

    result = arena.run_round_robin(
        ["v0", "v1", "v2"],
        games_per_pair=4,
        k_factor=32.0,
        base_elo=1000.0,
        anchor_key="v0",
        warmup=True,
        verbose=False,
        print_summary=True,  # Gọi luôn print_tournament_summary để bắt lỗi thiếu khóa hiển thị
    )

    # Mỗi bot chỉ warm-up 1 lần dù đấu nhiều cặp
    assert all(bot.warmup_calls == 1 for bot in created.values())
    assert len(result["matches"]) == 3

    # Mốc neo v0 == 1000.0 và đường cong sức mạnh tăng dần
    ratings = result["ratings"]
    assert math.isclose(ratings["v0"], 1000.0, abs_tol=1e-9)
    assert ratings["v0"] < ratings["v1"] < ratings["v2"]

    # Bảng xếp hạng sắp xếp giảm dần và đủ trường Contract 4
    leaderboard = result["leaderboard"]
    assert [row["key"] for row in leaderboard] == ["v2", "v1", "v0"]

    for row in leaderboard:
        assert row["wins"] + row["draws"] + row["losses"] == 8  # 4 ván/cặp * 2 đối thủ
        for field in ("elo", "winrate", "nodes_per_sec", "cutoffs", "tt_hits", "tt_move_hits"):
            assert field in row

    top_row = leaderboard[0]
    assert top_row["key"] == "v2"
    assert top_row["wins"] == 8
    assert top_row["cutoffs"] > 0
    assert top_row["tt_hits"] > 0
    assert top_row["tt_move_hits"] > 0
    assert top_row["nodes_per_sec"] > 0.0


def test_run_round_robin_without_anchor_conserves_mean_elo(monkeypatch) -> None:
    """Khi bot neo ('v0') không tham gia giải, trung bình Elo toàn giải bảo toàn đúng base_elo."""
    created: dict[str, MockTelemetryAgent] = {}
    monkeypatch.setattr(arena, "_create_agent", _make_mock_factory(created))

    result = arena.run_round_robin(
        ["v1", "v2"],
        games_per_pair=4,
        base_elo=1000.0,
        anchor_key="v0",
        warmup=True,
        verbose=False,
        print_summary=False,
    )

    ratings = result["ratings"]
    assert ratings["v2"] > ratings["v1"]
    assert math.isclose((ratings["v1"] + ratings["v2"]) / 2.0, 1000.0, abs_tol=1e-9)


# =============================================================================
# NHÓM 4: PHÒNG THỦ ĐẦU VÀO, _create_agent & TƯƠNG THÍCH NGƯỢC CLI
# =============================================================================

def test_create_agent_invalid_key_raises_value_error() -> None:
    with pytest.raises(ValueError):
        arena._create_agent("v99")


@pytest.mark.parametrize("bad_keys", [["v0"], ["v1", "v1"]])
def test_run_round_robin_requires_two_distinct_bots(bad_keys: list[str]) -> None:
    with pytest.raises(ValueError):
        arena.run_round_robin(bad_keys, games_per_pair=2, print_summary=False)


def test_cli_main_1v1_backward_compatible() -> None:
    """Kiểm tra tương thích ngược luồng CLI 1-vs-1 giữa V1Minimax và V0Random thật."""
    summary = arena.main(
        ["--agent-a", "v1", "--agent-b", "v0", "--games", "2", "--depth", "1", "--quiet"]
    )
    assert summary["num_games"] == 2
    assert summary["errors"] == {"A": 0, "B": 0}
    assert len(summary["game_scores_a"]) == 2
    assert "nodes_per_sec" in summary
    assert "total_cutoffs" in summary


class _ScriptedAgent(BaseAgent):
    """Agent giả trả về chuỗi nước đi định sẵn để test các nhánh phòng thủ của Arena."""

    def __init__(self, moves: list[object], name: str = "Scripted") -> None:
        super().__init__(name=name)
        self._moves = list(moves)
        self._idx = 0

    def reset(self) -> None:
        super().reset()
        self._idx = 0

    def get_move(self, board: Board, time_limit: float = 2.0):
        move = self._moves[self._idx]
        self._idx += 1
        return move


class _CrashingAgent(BaseAgent):
    def get_move(self, board: Board, time_limit: float = 2.0) -> tuple[int, int]:
        raise RuntimeError("Bot crashed unexpectedly")


class _BoardMutatingAgent(BaseAgent):
    """Cố tình sửa board nhận được để kiểm chứng Arena truyền bản copy độc lập."""

    def get_move(self, board: Board, time_limit: float = 2.0) -> tuple[int, int]:
        move = board.get_legal_moves()[0]
        board.grid.fill(BLACK)
        board.winner = BLACK
        return move


class _MinimalNoStatsAgent:
    """Mock agent không có thuộc tính last_stats để test tính an toàn của Arena."""

    name = "MinimalNoStats"

    def reset(self) -> None:
        pass

    def get_move(self, board: Board, time_limit: float = 2.0) -> tuple[int, int]:
        return board.get_legal_moves()[0]


def test_play_game_handles_illegal_format_and_bool() -> None:
    for bad_move in [(True, False), (7,), "7,7", (7.5, 7)]:
        bad_bot = _ScriptedAgent([bad_move], name="BadFormat")
        ok_bot = V0Random(seed=1)
        result = play_game(bad_bot, ok_bot)
        assert result["reason"] == "illegal_move"
        assert result["winner"] == WHITE
        assert result["loser"] == BLACK


def test_play_game_handles_out_of_bounds_and_occupied() -> None:
    oob_bot = _ScriptedAgent([(-1, 0)], name="OOB")
    res_oob = play_game(oob_bot, V0Random(seed=1))
    assert res_oob["reason"] == "illegal_move"
    assert res_oob["winner"] == WHITE
    assert res_oob["loser"] == BLACK

    # Đen đánh (7, 7), Trắng cố tình đánh đè (7, 7) -> Trắng bị xử thua
    black_bot = _ScriptedAgent([(7, 7)], name="BlackValid")
    white_bot = _ScriptedAgent([(7, 7)], name="WhiteOccupied")
    res_occ = play_game(black_bot, white_bot)
    assert res_occ["reason"] == "illegal_move"
    assert res_occ["winner"] == BLACK
    assert res_occ["loser"] == WHITE


def test_play_game_handles_agent_exception() -> None:
    result = play_game(_CrashingAgent(name="Crash"), V0Random(seed=2))
    assert result["reason"] == "agent_error"
    assert result["winner"] == WHITE
    assert result["loser"] == BLACK
    assert "Bot crashed unexpectedly" in (result["error"] or "")


def test_play_game_protects_real_board_from_mutation() -> None:
    result = play_game(_BoardMutatingAgent(name="Mutator"), V0Random(seed=3))
    assert result["reason"] in ("win", "draw")
    assert result["error"] is None
    assert result["moves"] >= 9


def test_play_game_tolerates_missing_last_stats() -> None:
    result = play_game(_MinimalNoStatsAgent(), V0Random(seed=4))
    assert result["reason"] in ("win", "draw")
    assert result["error"] is None


def test_run_match_validation_errors() -> None:
    bot = V0Random(seed=1)

    try:
        run_match(bot, V0Random(seed=2), num_games=0, verbose=False, print_summary=False)
        raise AssertionError("Phải raise ValueError khi num_games <= 0")
    except ValueError:
        pass

    try:
        run_match(bot, bot, num_games=2, verbose=False, print_summary=False)
        raise AssertionError("Phải raise ValueError khi hai AI cùng một instance")
    except ValueError:
        pass


def test_run_match_counts_wins_and_colors_on_error() -> None:
    # A luôn crash -> B thắng cả 4 ván (2 ván B cầm Trắng, 2 ván B cầm Đen), A bị tính 4 lỗi
    summary = run_match(
        _CrashingAgent(name="CrashA"),
        V0Random(seed=10),
        num_games=4,
        verbose=False,
        print_summary=False,
    )
    assert summary["wins_a"] == 0
    assert summary["wins_b"] == 4
    assert summary["draws"] == 0
    assert summary["errors"]["A"] == 4
    assert summary["errors"]["B"] == 0
    assert summary["wins_by_color"] == {
        "A_black": 0,
        "A_white": 0,
        "B_black": 2,
        "B_white": 2,
    }