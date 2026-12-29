from __future__ import annotations

from ai.bots.v0_random import V0Random
from ai.bots.v1_minimax import V1Minimax
from training.arena import run_match


def run_v1_vs_v0(
    num_games: int = 50,
    time_limit: float = 2.0,
    *,
    verbose: bool = True,
    print_summary: bool = True,
) -> dict:
    """Chạy benchmark V1Minimax vs V0Random thông qua `training.arena.run_match`."""
    agent_v1 = V1Minimax(depth=2, radius=1, seed=1)
    agent_v0 = V0Random(seed=100)
    return run_match(
        agent_a=agent_v1,
        agent_b=agent_v0,
        num_games=num_games,
        time_limit=time_limit,
        verbose=verbose,
        print_summary=print_summary,
    )


def test_v1_vs_v0_smoke_match() -> None:
    """Kiểm thử nhanh 2 ván (1 tiên, 1 hậu) qua `run_match` giữa V1Minimax và V0Random."""
    summary = run_v1_vs_v0(
        num_games=2,
        time_limit=2.0,
        verbose=False,
        print_summary=False,
    )

    assert summary["num_games"] == 2
    assert summary["errors"]["A"] == 0
    assert summary["errors"]["B"] == 0
    assert summary["wins_a"] + summary["wins_b"] + summary["draws"] == 2
    assert summary["wins_a"] == 2
    assert summary["wins_by_color"]["A_black"] == 1
    assert summary["wins_by_color"]["A_white"] == 1
    assert summary["max_depth"]["A"] == 2
    assert summary["total_nodes"]["A"] > 0


if __name__ == "__main__":
    run_v1_vs_v0(num_games=50, time_limit=2.0)
