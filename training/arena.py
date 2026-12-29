from __future__ import annotations

import argparse
import time
from numbers import Integral

from ai.base_agent import BaseAgent
from ai.bots.v0_random import V0Random
from ai.bots.v1_minimax import V1Minimax
from engine.board import BLACK, EMPTY, WHITE, Board


def play_game(
    black_agent: BaseAgent,
    white_agent: BaseAgent,
    time_limit: float = 2.0
) -> dict:
    """Chạy một ván đấu giữa hai AI."""

    board = Board()

    black_agent.reset()
    white_agent.reset()

    agents = {
        BLACK: black_agent,
        WHITE: white_agent
    }

    move_count = 0

    thinking_time = {
        BLACK: 0.0,
        WHITE: 0.0
    }

    ai_move_count = {
        BLACK: 0,
        WHITE: 0
    }

    bot_stats = {
        BLACK: {
            "nodes": 0,
            "depth": 0,
            "score": 0.0
        },
        WHITE: {
            "nodes": 0,
            "depth": 0,
            "score": 0.0
        }
    }

    while not board.is_game_over():

        current_player = board.current_player
        agent = agents[current_player]

        start_time = time.perf_counter()

        try:
            move = agent.get_move(board.copy(), time_limit)

        except Exception as exc:
            elapsed = time.perf_counter() - start_time
            thinking_time[current_player] += elapsed

            return {
                "winner": WHITE if current_player == BLACK else BLACK,
                "loser": current_player,
                "moves": move_count,
                "reason": "agent_error",
                "error": str(exc),
                "thinking_time": thinking_time,
                "ai_move_count": ai_move_count,
                "bot_stats": bot_stats
            }

        elapsed = time.perf_counter() - start_time
        thinking_time[current_player] += elapsed

        # Kiểm tra định dạng nước đi
        if (
            not isinstance(move, (tuple, list))
            or len(move) != 2
            or any(
                not isinstance(x, Integral) or isinstance(x, bool)
                for x in move
            )
        ):
            return {
                "winner": WHITE if current_player == BLACK else BLACK,
                "loser": current_player,
                "moves": move_count,
                "reason": "illegal_move",
                "error": f"Invalid move format: {move!r}",
                "thinking_time": thinking_time,
                "ai_move_count": ai_move_count,
                "bot_stats": bot_stats
            }

        row, col = int(move[0]), int(move[1])

        # Kiểm tra nước đi hợp lệ
        if not board.is_valid_move(row, col):
            return {
                "winner": WHITE if current_player == BLACK else BLACK,
                "loser": current_player,
                "moves": move_count,
                "reason": "illegal_move",
                "error": f"Illegal position: {move}",
                "thinking_time": thinking_time,
                "ai_move_count": ai_move_count,
                "bot_stats": bot_stats
            }

        # Lấy thống kê từ AI (an toàn ngay cả với agent tối giản không có last_stats)
        stats = getattr(agent, "last_stats", None) or {}

        bot_stats[current_player]["nodes"] += stats.get("nodes", 0)

        bot_stats[current_player]["depth"] = max(
            bot_stats[current_player]["depth"],
            stats.get("depth", 0)
        )

        bot_stats[current_player]["score"] = stats.get("score", 0.0)

        # Thực hiện nước đi
        if not board.make_move(row, col):
            return {
                "winner": WHITE if current_player == BLACK else BLACK,
                "loser": current_player,
                "moves": move_count,
                "reason": "illegal_move",
                "error": f"Move rejected: {move}",
                "thinking_time": thinking_time,
                "ai_move_count": ai_move_count,
                "bot_stats": bot_stats
            }

        move_count += 1
        ai_move_count[current_player] += 1

    # Xác định kết quả
    reason = "win" if board.winner != EMPTY else "draw"

    return {
        "winner": board.winner,
        "loser": None,
        "moves": move_count,
        "reason": reason,
        "error": None,
        "thinking_time": thinking_time,
        "ai_move_count": ai_move_count,
        "bot_stats": bot_stats
    }


def run_match(
    agent_a: BaseAgent,
    agent_b: BaseAgent,
    num_games: int = 50,
    time_limit: float = 2.0,
    verbose: bool = True,
    print_summary: bool = True,
) -> dict:
    """Chạy nhiều ván (luân phiên Đen/Trắng) và tổng hợp kết quả benchmark."""

    if num_games <= 0:
        raise ValueError("num_games phải lớn hơn 0")

    if agent_a is agent_b:
        raise ValueError("Hai AI phải là hai instance riêng biệt")

    wins_a = 0
    wins_b = 0
    draws = 0
    total_moves = 0

    total_thinking_time = {
        "A": 0.0,
        "B": 0.0
    }

    total_ai_moves = {
        "A": 0,
        "B": 0
    }

    total_nodes = {
        "A": 0,
        "B": 0
    }

    max_depth = {
        "A": 0,
        "B": 0
    }

    errors = {
        "A": 0,
        "B": 0
    }

    wins_by_color = {
        "A_black": 0,
        "A_white": 0,
        "B_black": 0,
        "B_white": 0
    }

    total_start = time.perf_counter()

    for game_idx in range(num_games):

        # Luân phiên màu Đen và Trắng
        if game_idx % 2 == 0:
            black_agent = agent_a
            white_agent = agent_b
            a_color = BLACK
        else:
            black_agent = agent_b
            white_agent = agent_a
            a_color = WHITE

        # Chạy một ván
        result = play_game(
            black_agent,
            white_agent,
            time_limit
        )

        total_moves += result["moves"]

        # Xác định người thắng
        winner = result["winner"]

        if winner == EMPTY:
            draws += 1

        elif winner == a_color:
            wins_a += 1

            if a_color == BLACK:
                wins_by_color["A_black"] += 1
            else:
                wins_by_color["A_white"] += 1

        else:
            wins_b += 1

            if a_color == BLACK:
                wins_by_color["B_white"] += 1
            else:
                wins_by_color["B_black"] += 1

        # Ánh xạ màu quân sang tên AI
        color_to_agent = {
            BLACK: "A" if a_color == BLACK else "B",
            WHITE: "B" if a_color == BLACK else "A"
        }

        # Tổng hợp thời gian, số lượt đi và node
        for color in (BLACK, WHITE):

            agent_name = color_to_agent[color]

            total_thinking_time[agent_name] += (
                result["thinking_time"][color]
            )

            total_ai_moves[agent_name] += (
                result["ai_move_count"][color]
            )

            total_nodes[agent_name] += (
                result["bot_stats"][color]["nodes"]
            )

            max_depth[agent_name] = max(
                max_depth[agent_name],
                result["bot_stats"][color]["depth"]
            )

        # Xác định AI gây lỗi
        if result["reason"] in ("illegal_move", "agent_error"):

            loser = result["loser"]
            loser_name = color_to_agent[loser]

            errors[loser_name] += 1

        if verbose:
            print(
                f"Ván {game_idx + 1}/{num_games}: "
                f"Winner={winner}, "
                f"Moves={result['moves']}, "
                f"Reason={result['reason']}"
            )

    total_time = time.perf_counter() - total_start

    # Tính tỷ lệ thắng
    winrate_a = wins_a / num_games * 100
    winrate_b = wins_b / num_games * 100
    drawrate = draws / num_games * 100

    # Số nước trung bình mỗi ván
    average_moves = total_moves / num_games

    # Thời gian suy nghĩ trung bình mỗi nước
    average_thinking_time = {
        "A": total_thinking_time["A"] / max(total_ai_moves["A"], 1),
        "B": total_thinking_time["B"] / max(total_ai_moves["B"], 1)
    }

    # Node trung bình mỗi nước
    average_nodes = {
        "A": total_nodes["A"] / max(total_ai_moves["A"], 1),
        "B": total_nodes["B"] / max(total_ai_moves["B"], 1)
    }

    summary = {
        "agent_a": agent_a.name,
        "agent_b": agent_b.name,
        "num_games": num_games,

        "wins_a": wins_a,
        "wins_b": wins_b,
        "draws": draws,

        "winrate_a": winrate_a,
        "winrate_b": winrate_b,
        "drawrate": drawrate,

        "average_moves": average_moves,

        "total_thinking_time": total_thinking_time,
        "average_thinking_time": average_thinking_time,

        "total_ai_moves": total_ai_moves,
        "total_nodes": total_nodes,
        "average_nodes": average_nodes,
        "max_depth": max_depth,

        "wins_by_color": wins_by_color,
        "errors": errors,

        "total_time": total_time
    }

    if print_summary:
        print_match_summary(summary)

    return summary


def print_match_summary(summary: dict) -> None:
    """In bảng tổng kết kết quả giải đấu Arena ra terminal."""
    num_games = summary["num_games"]
    a_black_games = (num_games + 1) // 2
    a_white_games = num_games // 2
    b_black_games = a_white_games
    b_white_games = a_black_games

    wbc = summary["wins_by_color"]

    print("\n========== KẾT QUẢ ARENA ==========")
    print(f"AI A: {summary['agent_a']}")
    print(f"AI B: {summary['agent_b']}")
    print(f"Số ván: {num_games}")
    print(f"A thắng: {summary['wins_a']} ({summary['winrate_a']:.2f}%)")
    print(f"B thắng: {summary['wins_b']} ({summary['winrate_b']:.2f}%)")
    print(f"Hòa: {summary['draws']} ({summary['drawrate']:.2f}%)")
    print(f"Số nước trung bình/ván: {summary['average_moves']:.2f}")

    print("\n========== THỐNG KÊ THẮNG THEO MÀU ==========")
    print(f"A cầm Đen (tiên): {wbc['A_black']}/{a_black_games}")
    print(f"A cầm Trắng (hậu): {wbc['A_white']}/{a_white_games}")
    print(f"B cầm Đen (tiên): {wbc['B_black']}/{b_black_games}")
    print(f"B cầm Trắng (hậu): {wbc['B_white']}/{b_white_games}")

    print("\n========== THỐNG KÊ THỜI GIAN ==========")
    print(f"Tổng thời gian Arena: {summary['total_time']:.2f}s")
    print(
        f"AI A: Tổng {summary['total_thinking_time']['A']:.4f}s | "
        f"Trung bình {summary['average_thinking_time']['A']:.4f}s/nước"
    )
    print(
        f"AI B: Tổng {summary['total_thinking_time']['B']:.4f}s | "
        f"Trung bình {summary['average_thinking_time']['B']:.4f}s/nước"
    )

    print("\n========== THỐNG KÊ TÌM KIẾM ==========")
    print(
        f"AI A: {summary['total_ai_moves']['A']} lượt | "
        f"Tổng node: {summary['total_nodes']['A']} | "
        f"TB: {summary['average_nodes']['A']:.2f} node/nước | "
        f"Max depth: {summary['max_depth']['A']}"
    )
    print(
        f"AI B: {summary['total_ai_moves']['B']} lượt | "
        f"Tổng node: {summary['total_nodes']['B']} | "
        f"TB: {summary['average_nodes']['B']:.2f} node/nước | "
        f"Max depth: {summary['max_depth']['B']}"
    )

    print("\n========== THỐNG KÊ LỖI ==========")
    print(f"Lỗi A: {summary['errors']['A']} | Lỗi B: {summary['errors']['B']}")
    print("=====================================")


def _create_agent(
    bot_key: str,
    *,
    depth: int = 2,
    radius: int = 1,
    seed: int | None = None,
) -> BaseAgent:
    """Khởi tạo bot theo tên ngắn dùng cho CLI."""
    key = bot_key.lower()
    if key == "v0":
        return V0Random(seed=seed)
    if key == "v1":
        return V1Minimax(depth=depth, radius=radius, seed=seed)
    raise ValueError(f"Bot không được hỗ trợ: {bot_key!r} (hỗ trợ: v0, v1)")


def main(argv: list[str] | None = None) -> dict:
    """Điểm khởi chạy CLI: `python -m training.arena --games 50`."""
    parser = argparse.ArgumentParser(
        description="Gumoku AI Headless Arena - Đánh giá & benchmark các phiên bản Bot."
    )
    parser.add_argument("--agent-a", default="v1", choices=("v0", "v1"), help="Bot A (mặc định: v1)")
    parser.add_argument("--agent-b", default="v0", choices=("v0", "v1"), help="Bot B (mặc định: v0)")
    parser.add_argument("--games", type=int, default=50, help="Tổng số ván đấu (mặc định: 50)")
    parser.add_argument("--time-limit", type=float, default=2.0, help="Giới hạn thời gian/nước (giây)")
    parser.add_argument("--depth", type=int, default=2, help="Độ sâu tìm kiếm cho v1 (mặc định: 2)")
    parser.add_argument("--radius", type=int, default=1, help="Bán kính sinh nước cho v1 (mặc định: 1)")
    parser.add_argument("--seed-a", type=int, default=1, help="Seed RNG cho Bot A (mặc định: 1)")
    parser.add_argument("--seed-b", type=int, default=100, help="Seed RNG cho Bot B (mặc định: 100)")
    parser.add_argument("--quiet", action="store_true", help="Ẩn log từng ván, chỉ in bảng tổng kết")

    args = parser.parse_args(argv)

    agent_a = _create_agent(args.agent_a, depth=args.depth, radius=args.radius, seed=args.seed_a)
    agent_b = _create_agent(args.agent_b, depth=args.depth, radius=args.radius, seed=args.seed_b)

    return run_match(
        agent_a=agent_a,
        agent_b=agent_b,
        num_games=args.games,
        time_limit=args.time_limit,
        verbose=not args.quiet,
        print_summary=True,
    )


if __name__ == "__main__":
    main()


