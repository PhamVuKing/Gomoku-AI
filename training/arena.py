from __future__ import annotations

import argparse
import time
from numbers import Integral
from itertools import combinations
from typing import Iterable

from ai.base_agent import BaseAgent
from ai.bots.v0_random import V0Random
from ai.bots.v1_minimax import V1Minimax
from engine.board import BLACK, EMPTY, WHITE, Board


def _warmup_agent(agent: BaseAgent) -> None:
    # Kiểm tra xem agent có phương thức warmup không
    warmup_fn = getattr(agent, "warmup", None)

    if callable(warmup_fn):   # Nếu có phương thức warmup và có thể gọi được, thì gọi warmpup và reset stat của agent
        warmup_fn()
        agent.reset()



def expected_score(rating_a: float, rating_b: float) -> float:
    E_A = 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))

    return E_A


def update_elo(
    rating_a: float,
    rating_b: float,
    score_a: float,
    k_factor: float = 32.0,
) -> tuple[float, float]:
    # Cập nhật elo
    if score_a not in (0.0, 0.5, 1.0) or k_factor <= 0:
        raise ValueError("score_a phải thuộc {0.0, 0.5, 1.0} và k_factor phải > 0.")
    
    exp_a = expected_score(rating_a, rating_b)
    exp_b = 1 - exp_a

    score_b = 1 - score_a

    return (rating_a + k_factor * (score_a - exp_a), rating_b + k_factor * (score_b - exp_b))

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
            "score": 0.0,
            "cutoffs": 0,
            "tt_hits": 0,
            "tt_move_hits": 0
        },
        WHITE: {
            "nodes": 0,
            "depth": 0,
            "score": 0.0,
            "cutoffs": 0,
            "tt_hits": 0,
            "tt_move_hits": 0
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
        bot_stats[current_player]["cutoffs"] += int(stats.get("cutoffs", 0))
        bot_stats[current_player]["tt_hits"] += int(stats.get("tt_hits", 0))
        bot_stats[current_player]["tt_move_hits"] += int(stats.get("tt_move_hits", 0))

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
    warmup: bool = True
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

    total_cutoffs = {
        "A": 0,
        "B": 0
    }

    total_tt_hits = {
        "A": 0,
        "B": 0
    }

    total_tt_move_hits = {
        "A": 0,
        "B": 0
    }

    game_scores_a: list[float] = []

    if warmup:
        _warmup_agent(agent_a)
        _warmup_agent(agent_b)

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
            game_scores_a.append(0.5)

        elif winner == a_color:
            wins_a += 1
            game_scores_a.append(1.0)

            if a_color == BLACK:
                wins_by_color["A_black"] += 1
            else:
                wins_by_color["A_white"] += 1

        else:
            wins_b += 1
            game_scores_a.append(0.0)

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

            total_cutoffs[agent_name] += (
                result["bot_stats"][color]["cutoffs"]
            )

            total_tt_hits[agent_name] += (
                result["bot_stats"][color]["tt_hits"]
            )

            total_tt_move_hits[agent_name] += (
                result["bot_stats"][color]["tt_move_hits"]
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

    nodes_per_sec = {
        "A": total_nodes["A"] / total_thinking_time["A"] if total_thinking_time["A"] > 0 else 0.0,
        "B": total_nodes["B"] / total_thinking_time["B"] if total_thinking_time["B"] > 0 else 0.0
    }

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
        "total_cutoffs": total_cutoffs,
        "total_tt_hits": total_tt_hits,
        "total_tt_move_hits": total_tt_move_hits,

        "wins_by_color": wins_by_color,
        "errors": errors,

        "total_time": total_time,

        "nodes_per_sec": nodes_per_sec,
        "game_scores_a": game_scores_a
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
    for side in ("A", "B"):
        print(
            f"AI {side}: {summary['total_ai_moves'][side]} lượt | "
            f"Tổng node: {summary['total_nodes'][side]:,d} | "
            f"TB: {summary['average_nodes'][side]:.2f} node/nước | "
            f"Tốc độ: {summary['nodes_per_sec'][side]:,.1f} nodes/s | "
            f"Max depth: {summary['max_depth'][side]} | "
            f"Cutoffs: {summary['total_cutoffs'][side]:,d} | "
            f"TT hits: {summary['total_tt_hits'][side]:,d} | "
            f"TT move hits: {summary['total_tt_move_hits'][side]:,d}"
        )

    print("\n========== THỐNG KÊ LỖI ==========")
    print(f"Lỗi A: {summary['errors']['A']} | Lỗi B: {summary['errors']['B']}")
    print("=====================================")


def run_round_robin(
    agent_keys: Iterable[str],
    *,
    games_per_pair: int = 20,
    time_limit: float = 2.0,
    depth: int | None = None,
    radius: int | None = None,
    k_factor: float = 32.0,
    base_elo: float = 1000.0,
    anchor_key: str | None = "v0",
    warmup: bool = True,
    verbose: bool = False,
    print_summary: bool = True,
) -> dict:
    # Nhận key cho từng bot (v0 - v4)
    keys = list(dict.fromkeys(k.lower() for k in agent_keys))
    if len(keys) < 2:
        raise ValueError("Cần ít nhất 2 phiên bản bot khác nhau.")
    if games_per_pair <= 0:
        raise ValueError("games_per_pair phải lớn hơn 0.")
    if k_factor <= 0:
        raise ValueError("k_factor phải lớn hơn 0.")

    # Khởi tạo và warm-up từng bot 1 lần duy nhất
    bots: dict[str, BaseAgent] = {}
    for idx, key in enumerate(keys):
        bot = _create_agent(key, depth=depth, radius=radius, seed=100 + idx)
        if warmup:
            _warmup_agent(bot)
        bots[key] = bot

    # Khởi tạo kho lưu kết quả cặp đấu & hồ sơ cộng dồn chỉ số cho từng bot
    matches: dict[tuple[str, str], dict] = {}
    agg_stats: dict[str, dict[str, int | float]] = {
        k: {
            "wins": 0,
            "draws": 0,
            "losses": 0,
            "total_nodes": 0,
            "total_time": 0.0,
            "total_moves": 0,
            "total_cutoffs": 0,
            "total_tt_hits": 0,
            "total_tt_move_hits": 0,
        }
        for k in keys
    }

    # Đấu vòng tròn từng cặp và cộng dồn vào agg_stats
    for key_a, key_b in combinations(keys, 2):
        match = run_match(
            agent_a=bots[key_a],
            agent_b=bots[key_b],
            num_games=games_per_pair,
            time_limit=time_limit,
            verbose=verbose,
            print_summary=False,
            warmup=False,
        )
        matches[(key_a, key_b)] = match

        agg_stats[key_a]["wins"] += match["wins_a"]
        agg_stats[key_a]["draws"] += match["draws"]
        agg_stats[key_a]["losses"] += match["wins_b"]

        agg_stats[key_b]["wins"] += match["wins_b"]
        agg_stats[key_b]["draws"] += match["draws"]
        agg_stats[key_b]["losses"] += match["wins_a"]

        for side, bot_key in (("A", key_a), ("B", key_b)):
            agg_stats[bot_key]["total_nodes"] += match["total_nodes"][side]
            agg_stats[bot_key]["total_time"] += match["total_thinking_time"][side]
            agg_stats[bot_key]["total_moves"] += match["total_ai_moves"][side]
            agg_stats[bot_key]["total_cutoffs"] += match["total_cutoffs"][side]
            agg_stats[bot_key]["total_tt_hits"] += match["total_tt_hits"][side]
            agg_stats[bot_key]["total_tt_move_hits"] += match["total_tt_move_hits"][side]

    # Cập nhật Elo theo kiểu đan xen từng lượt (Interleaved Rounds)
    ratings: dict[str, float] = {k: float(base_elo) for k in keys}

    for g_idx in range(games_per_pair):
        for (key_a, key_b), match in matches.items():
            score_a = match["game_scores_a"][g_idx]
            ratings[key_a], ratings[key_b] = update_elo(
                ratings[key_a],
                ratings[key_b],
                score_a,
                k_factor=k_factor,
            )
        
    # Tịnh tiến điểm toàn giải đấu, giữ cho v0 luôn là 1000 điểm (mốc nhất quán)
    if anchor_key is not None and anchor_key in ratings:
        shift = float(base_elo) - ratings[anchor_key]
        for k in ratings:
            ratings[k] += shift

    # Bước 6: Tạo bảng xếp hạng `leaderboard` sắp xếp giảm dần theo Elo
    leaderboard: list[dict[str, str | int | float]] = []

    for k in keys:
        s = agg_stats[k]
        wins = int(s["wins"])
        draws = int(s["draws"])
        losses = int(s["losses"])
        total_games = wins + draws + losses

        winrate = (wins / total_games * 100.0) if total_games > 0 else 0.0
        nodes_per_sec = (
            float(s["total_nodes"]) / float(s["total_time"])
            if s["total_time"] > 0.0
            else 0.0
        )

        leaderboard.append(
            {
                "key": k,
                "name": bots[k].name,
                "elo": float(ratings[k]),
                "wins": wins,
                "draws": draws,
                "losses": losses,
                "winrate": winrate,
                "nodes_per_sec": nodes_per_sec,
                "cutoffs": int(s["total_cutoffs"]),
                "tt_hits": int(s["total_tt_hits"]),
                "tt_move_hits": int(s["total_tt_move_hits"])
            }
        )

    leaderboard.sort(key=lambda row: (row["elo"], row["winrate"]), reverse=True)

    result = {
        "agents": keys,
        "games_per_pair": games_per_pair,
        "ratings": ratings,
        "leaderboard": leaderboard,
        "matches": matches,
    }

    if print_summary:
        print_tournament_summary(result)

    return result

def print_tournament_summary(result: dict) -> None:
    """In bảng xếp hạng Elo và kết quả đối đầu từng cặp của giải đấu vòng tròn."""
    leaderboard = result["leaderboard"]
    matches = result["matches"]
    games_per_pair = result["games_per_pair"]

    print("\n" + "=" * 98)
    print(
        f"BẢNG XẾP HẠNG GIẢI ĐẤU VÒNG TRÒN "
        f"({len(result['agents'])} bot | {games_per_pair} ván/cặp)"
    )
    print("=" * 98)
    print(
        f"{'#':<3} {'Bot':<18} {'Elo':>8} {'W-D-L':>11} {'Win%':>7} "
        f"{'Nodes/s':>12} {'Cutoffs':>11} {'TT Hits':>10} {'TT Moves':>10}"
    )
    print("-" * 98)

    for rank, row in enumerate(leaderboard, start=1):
        wdl = f"{row['wins']}-{row['draws']}-{row['losses']}"
        label = f"{row['key']} ({row['name']})"
        print(
            f"{rank:<3} {label:<18} {row['elo']:>8.1f} {wdl:>11} {row['winrate']:>6.1f}% "
            f"{row['nodes_per_sec']:>12,.1f} {row['cutoffs']:>11,d} "
            f"{row['tt_hits']:>10,d} {row['tt_move_hits']:>10,d}"
        )

    print("\n--- KẾT QUẢ ĐỐI ĐẦU TỪNG CẶP ---")
    for (key_a, key_b), match in matches.items():
        print(
            f"  {key_a:<4} vs {key_b:<4} | "
            f"{key_a} thắng: {match['wins_a']:>2} ({match['winrate_a']:>5.1f}%) | "
            f"Hòa: {match['draws']:>2} | "
            f"{key_b} thắng: {match['wins_b']:>2} ({match['winrate_b']:>5.1f}%)"
        )
    print("=" * 98)


SUPPORTED_BOTS: tuple[str, ...] = ("v0", "v1", "v2", "v3")


def _create_agent(
    bot_key: str,
    *,
    depth: int | None = None,
    radius: int | None = None,
    seed: int | None = None,
) -> BaseAgent:

    key = bot_key.lower()
    if key == "v0":
        return V0Random(seed=seed)
    
    elif key == "v1":
        kwargs = {"seed": seed}

        if depth is not None:
            kwargs["depth"] = depth
        if radius is not None:
            kwargs["radius"] = radius

        return V1Minimax(**kwargs)

    # * Phòng thủ ở đây vì v2 và v3 chưa có
    elif key == "v2":   # * Phải kiểm tra lại dựa trên chữ ký của V2 và V3 (ở đây chỉ gọi tạm thời depth và radius)
        try:
            from ai.bots.v2_alphabeta import V2AlphaBeta
        except ImportError as exc:
            raise ImportError("Chưa có module ai.bots.v2_alphabeta (nhánh feat/w2-search chưa merge).") from exc

        kwargs = {}

        if depth is not None:
            kwargs["depth"] = depth
        if radius is not None:
            kwargs["radius"] = radius

        return V2AlphaBeta(**kwargs)

    elif key == "v3":
        try:
            from ai.bots.v3_optimized import V3Optimized
        except ImportError as exc:
            raise ImportError("Chưa có module ai.bots.v3_optimized (nhánh feat/w2-search chưa merge).") from exc

        kwargs = {}

        if depth is not None:
            kwargs["depth"] = depth
        if radius is not None:
            kwargs["radius"] = radius

        return V3Optimized(**kwargs)

    raise ValueError(f"Bot không được hỗ trợ: {bot_key!r} (hỗ trợ: {', '.join(SUPPORTED_BOTS)})")


def main(argv: list[str] | None = None) -> dict:
    """Điểm khởi chạy CLI cho đấu 1-vs-1 và giải đấu vòng tròn Elo."""
    parser = argparse.ArgumentParser(
        description="Gumoku AI Headless Arena - Đánh giá & benchmark các phiên bản Bot."
    )
    parser.add_argument("--agent-a", default="v1", choices=SUPPORTED_BOTS, help="Bot A (mặc định: v1)")
    parser.add_argument("--agent-b", default="v0", choices=SUPPORTED_BOTS, help="Bot B (mặc định: v0)")
    parser.add_argument(
        "--tournament",
        nargs="+",
        choices=SUPPORTED_BOTS,
        default=None,
        help="Chạy giải đấu vòng tròn & xếp hạng Elo (vd: --tournament v0 v1 v2 v3)",
    )
    parser.add_argument("--games", type=int, default=50, help="Số ván đấu / số ván mỗi cặp (mặc định: 50)")
    parser.add_argument("--time-limit", type=float, default=2.0, help="Giới hạn thời gian/nước (giây)")
    parser.add_argument("--depth", type=int, default=None, help="Ghi đè độ sâu tìm kiếm (mặc định: theo từng bot)")
    parser.add_argument("--radius", type=int, default=None, help="Ghi đè bán kính sinh nước (mặc định: theo từng bot)")
    parser.add_argument("--k-factor", type=float, default=32.0, help="Hệ số K cho công thức Elo (mặc định: 32.0)")
    parser.add_argument("--no-warmup", action="store_true", help="Tắt bước JIT warm-up trước khi bấm giờ")
    parser.add_argument("--seed-a", type=int, default=1, help="Seed RNG cho Bot A (mặc định: 1)")
    parser.add_argument("--seed-b", type=int, default=100, help="Seed RNG cho Bot B (mặc định: 100)")
    parser.add_argument("--quiet", action="store_true", help="Ẩn log từng ván, chỉ in bảng tổng kết")

    args = parser.parse_args(argv)
    use_warmup = not args.no_warmup

    if args.tournament:
        return run_round_robin(
            agent_keys=args.tournament,
            games_per_pair=args.games,
            time_limit=args.time_limit,
            depth=args.depth,
            radius=args.radius,
            k_factor=args.k_factor,
            warmup=use_warmup,
            verbose=not args.quiet,
            print_summary=True,
        )

    agent_a = _create_agent(args.agent_a, depth=args.depth, radius=args.radius, seed=args.seed_a)
    agent_b = _create_agent(args.agent_b, depth=args.depth, radius=args.radius, seed=args.seed_b)

    return run_match(
        agent_a=agent_a,
        agent_b=agent_b,
        num_games=args.games,
        time_limit=args.time_limit,
        verbose=not args.quiet,
        print_summary=True,
        warmup=use_warmup,
    )

if __name__ == "__main__":
    main()