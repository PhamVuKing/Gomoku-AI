
from ai.bots.v0_random import V0Random
from training.arena import play_game


def test_v0_vs_v0_10_games():
    """
    Kiểm tra hai bot V0Random đấu với nhau trong 10 ván.
    """

    total_games = 10

    for seed in range(total_games):
        # Tạo hai bot với seed khác nhau
        agent_black = V0Random(seed=seed)
        agent_white = V0Random(seed=seed + 100)

        # Chạy một ván đấu
        result = play_game(
            black_agent=agent_black,
            white_agent=agent_white,
            time_limit=2.0
        )

        # Kiểm tra ván đấu kết thúc hợp lệ
        assert result["reason"] in ("win", "draw"), (
            f"Ván {seed + 1}: Kết thúc không hợp lệ: {result}"
        )

        # Kiểm tra không có lỗi từ bot
        assert result["error"] is None, (
            f"Ván {seed + 1}: Có lỗi: {result['error']}"
        )

        # Kiểm tra số nước đi hợp lệ
        assert result["moves"] > 0, (
            f"Ván {seed + 1}: Không có nước đi nào"
        )
