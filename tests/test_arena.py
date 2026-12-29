from __future__ import annotations

from ai.base_agent import BaseAgent
from ai.bots.v0_random import V0Random
from engine.board import BLACK, WHITE, Board
from training.arena import play_game, run_match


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
