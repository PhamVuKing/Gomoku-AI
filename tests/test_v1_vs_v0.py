
import time

from ai.bots.v0_random import V0Random
from ai.bots.v1_minimax import V1Minimax
from training.arena import play_game
from engine.board import BLACK, WHITE, EMPTY


def run_v1_vs_v0(num_games=50, time_limit=2.0):

    v1_wins = 0
    v0_wins = 0
    draws = 0

    v1_black = 0
    v1_white = 0

    # Thống kê thời gian
    v1_total_time = 0.0
    v0_total_time = 0.0

    v1_total_moves = 0
    v0_total_moves = 0

    total_moves = 0

    errors_v1 = 0
    errors_v0 = 0

    total_nodes_v1 = 0
    total_nodes_v0 = 0

    max_depth_v1 = 0
    max_depth_v0 = 0

    arena_start = time.perf_counter()

    for game_index in range(num_games):

        agent_v1 = V1Minimax(
            depth=2,
            radius=1,
            seed=game_index + 1
        )

        agent_v0 = V0Random(
            seed=game_index + 100
        )

        # Luân phiên màu quân
        if game_index % 2 == 0:
            black_agent = agent_v1
            white_agent = agent_v0
            v1_color = BLACK
            v1_black += 1
        else:
            black_agent = agent_v0
            white_agent = agent_v1
            v1_color = WHITE
            v1_white += 1

        # Chạy một ván
        result = play_game(
            black_agent=black_agent,
            white_agent=white_agent,
            time_limit=time_limit
        )

        total_moves += result["moves"]

        # Xác định số lượt và thời gian của từng bot
        if v1_color == BLACK:
            v1_color_key = BLACK
            v0_color_key = WHITE
        else:
            v1_color_key = WHITE
            v0_color_key = BLACK

        v1_total_time += result["thinking_time"][v1_color_key]
        v0_total_time += result["thinking_time"][v0_color_key]

        v1_total_moves += result["ai_move_count"][v1_color_key]
        v0_total_moves += result["ai_move_count"][v0_color_key]

        # Thống kê nodes và depth
        total_nodes_v1 += result["bot_stats"][v1_color_key]["nodes"]
        total_nodes_v0 += result["bot_stats"][v0_color_key]["nodes"]

        max_depth_v1 = max(
            max_depth_v1,
            result["bot_stats"][v1_color_key]["depth"]
        )

        max_depth_v0 = max(
            max_depth_v0,
            result["bot_stats"][v0_color_key]["depth"]
        )

        # Kiểm tra lỗi
        if result["reason"] in ("illegal_move", "agent_error"):
            if result["loser"] == v1_color:
                errors_v1 += 1
            else:
                errors_v0 += 1

        # Xác định người thắng
        elif result["winner"] == EMPTY:
            draws += 1

        elif result["winner"] == v1_color:
            v1_wins += 1

        else:
            v0_wins += 1

        # In kết quả từng ván
        print(
            f"Ván {game_index + 1}/{num_games}: "
            f"Winner={result['winner']}, "
            f"Moves={result['moves']}, "
            f"Reason={result['reason']}"
        )

    # Tổng thời gian Arena
    total_arena_time = time.perf_counter() - arena_start

    # Thời gian trung bình mỗi nước
    v1_avg_time = (
        v1_total_time / v1_total_moves
        if v1_total_moves else 0
    )

    v0_avg_time = (
        v0_total_time / v0_total_moves
        if v0_total_moves else 0
    )

    # Nodes trung bình mỗi nước
    v1_avg_nodes = (
        total_nodes_v1 / v1_total_moves
        if v1_total_moves else 0
    )

    v0_avg_nodes = (
        total_nodes_v0 / v0_total_moves
        if v0_total_moves else 0
    )

    # In kết quả
    print("\n========== KẾT QUẢ ARENA ==========")
    print("AI A: V1Minimax")
    print("AI B: V0Random")

    print(f"Số ván: {num_games}")
    print(f"A thắng: {v1_wins}")
    print(f"B thắng: {v0_wins}")
    print(f"Hòa: {draws}")

    print(f"Winrate A: {v1_wins / num_games * 100:.2f}%")
    print(f"Winrate B: {v0_wins / num_games * 100:.2f}%")
    print(f"Tỷ lệ hòa: {draws / num_games * 100:.2f}%")

    print(
        f"Số nước trung bình/ván: "
        f"{total_moves / num_games:.2f}"
    )

    print("\n========== THỐNG KÊ THEO MÀU ==========")
    print(f"A_black: {v1_black}")
    print(f"A_white: {v1_white}")
    print(f"B_black: {v1_white}")
    print(f"B_white: {v1_black}")

    print("\n========== THỐNG KÊ THỜI GIAN ==========")
    print(f"Tổng thời gian Arena: {total_arena_time:.2f}s")

    print(
        f"AI A: Tổng {v1_total_time:.4f}s | "
        f"Trung bình {v1_avg_time:.4f}s/nước"
    )

    print(
        f"AI B: Tổng {v0_total_time:.4f}s | "
        f"Trung bình {v0_avg_time:.4f}s/nước"
    )

    print("\n========== THỐNG KÊ MINIMAX ==========")
    print("\nAI A:")
    print(f"  Tổng lượt đi: {v1_total_moves}")
    print(f"  Tổng node: {total_nodes_v1}")
    print(f"  Node trung bình/nước: {v1_avg_nodes:.2f}")
    print(f"  Độ sâu tìm kiếm lớn nhất: {max_depth_v1}")

    print("\nAI B:")
    print(f"  Tổng lượt đi: {v0_total_moves}")
    print(f"  Tổng node: {total_nodes_v0}")
    print(f"  Node trung bình/nước: {v0_avg_nodes:.2f}")
    print(f"  Độ sâu tìm kiếm lớn nhất: {max_depth_v0}")

    print("\n========== THỐNG KÊ LỖI ==========")
    print(f"Lỗi A: {errors_v1}")
    print(f"Lỗi B: {errors_v0}")

    print("\n========== KẾT THÚC BENCHMARK ==========")

    return {
        "v1_wins": v1_wins,
        "v0_wins": v0_wins,
        "draws": draws,
        "v1_avg_time": v1_avg_time,
        "v0_avg_time": v0_avg_time,
        "total_arena_time": total_arena_time
    }


if __name__ == "__main__":
    run_v1_vs_v0(num_games=50, time_limit=2.0)
