# BÁO CÁO ARENA – TUẦN 1 (Gumoku AI)

### 1. Kiểm thử tự động Arena & Bot Baseline
- **V0 vs V0 (10 ván):** `tests/test_v0_vs_v0.py` (`test_v0_vs_v0_10_games`) — **PASSED**
- **V1 vs V0 (smoke test 2 ván qua `run_match`):** `tests/test_v1_vs_v0.py` (`test_v1_vs_v0_smoke_match`) — **PASSED**
- **Phòng thủ & kiểm tra hợp lệ của Arena (7 test):** `tests/test_arena.py` — **PASSED**
- **Tổng hợp toàn dự án:** 29/29 unit tests (`test_engine`, `test_v1_minimax`, `test_v0_vs_v0`, `test_v1_vs_v0`, `test_arena`) — **PASSED**

### 2. Benchmark chính thức: V1Minimax vs V0Random (50 ván)
- **Lệnh chạy:** `python -m training.arena --games 50`
- **Cấu hình:** `V1Minimax(depth=2, radius=1, seed=1)` vs `V0Random(seed=100)`, `time_limit=2.0s`
- **Kết quả:** **PASSED** (đạt KPI Tuần 1: 50 ván luân phiên 25 tiên / 25 hậu, 0 lỗi, winrate > 90%)

```text
========== KẾT QUẢ ARENA ==========
AI A: V1Minimax
AI B: V0Random
Số ván: 50
A thắng: 50 (100.00%)
B thắng: 0 (0.00%)
Hòa: 0 (0.00%)
Số nước trung bình/ván: 14.70

========== THỐNG KÊ THẮNG THEO MÀU ==========
A cầm Đen (tiên): 25/25
A cầm Trắng (hậu): 25/25
B cầm Đen (tiên): 0/25
B cầm Trắng (hậu): 0/25

========== THỐNG KÊ THỜI GIAN ==========
Tổng thời gian Arena: 43.33s
AI A: Tổng 43.3013s | Trung bình 0.1140s/nước
AI B: Tổng 0.0186s | Trung bình 0.0001s/nước

========== THỐNG KÊ TÌM KIẾM ==========
AI A: 380 lượt | Tổng node: 647737 | TB: 1704.57 node/nước | Max depth: 2
AI B: 355 lượt | Tổng node: 0 | TB: 0.00 node/nước | Max depth: 0

========== THỐNG KÊ LỖI ==========
Lỗi A: 0 | Lỗi B: 0
=====================================
```
