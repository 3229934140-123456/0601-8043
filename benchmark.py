"""
并发跳表性能压测

对比：
- SkipList:       互斥锁版本
- RWSkipList:     读写锁版本

场景：
1. 纯写入
2. 纯读取
3. 读多写少（90%读 + 10%写）
4. 均衡读写（50%读 + 50%写）
"""

import argparse
import threading
import time
from typing import Type, Any

from skiplist import SkipList, RWSkipList


N = 5000          # 索引大小
OPS = 50_000      # 每个线程的操作数
THREADS = 8       # 线程数


def int_less(a, b):
    return a < b


def int_eq(a, b):
    return a == b


def build_sl(cls):
    sl = cls(int_less, int_eq)
    for i in range(N):
        sl.insert(i, i * 10)
    return sl


def bench(name: str, cls: Type[Any], read_pct: int, threads: int = THREADS,
          ops: int = OPS) -> float:
    """运行压测，返回总耗时（秒）"""
    sl = build_sl(cls)
    barrier = threading.Barrier(threads)
    errors = []

    write_pct = 100 - read_pct

    def worker(tid: int):
        try:
            barrier.wait()
            for i in range(ops):
                op = i % 100
                key = (tid * ops + i) % N
                if op < read_pct:
                    sl.search(key)
                else:
                    if i % 2 == 0:
                        sl.insert(key, key * 10 + tid)
                    else:
                        sl.delete(key)
                        sl.insert(key, key * 10 + tid)
        except Exception as e:
            errors.append(str(e))

    t_list = []
    start = time.perf_counter()
    for t in range(threads):
        th = threading.Thread(target=worker, args=(t,))
        t_list.append(th)
        th.start()
    for th in t_list:
        th.join()
    elapsed = time.perf_counter() - start

    total_ops = threads * ops
    qps = total_ops / elapsed if elapsed > 0 else 0

    scenario = f"{read_pct}%读/{write_pct}%写"
    if errors:
        print(f"  ❌ 错误: {errors[:3]}")
    print(
        f"  [{name:<10}] {scenario:<12} | "
        f"耗时 {elapsed:7.3f}s | "
        f"QPS {qps:>10,.0f}"
    )
    return elapsed


def run_all():
    print("=" * 72)
    print(f"并发跳表性能压测")
    print(f"  索引大小: {N:,}  |  线程数: {THREADS}  |  每线程操作: {OPS:,}")
    print(f"  总操作数: {THREADS * OPS:,}")
    print("=" * 72)

    scenarios = [
        ("纯写入", 0),
        ("纯读取", 100),
        ("读多写少", 90),
        ("均衡读写", 50),
    ]

    total_mutex = 0.0
    total_rw = 0.0

    for scenario_name, read_pct in scenarios:
        print(f"\n▶ 场景: {scenario_name}")
        t_mutex = bench("Mutex锁", SkipList, read_pct)
        t_rw = bench("读写锁", RWSkipList, read_pct)
        total_mutex += t_mutex
        total_rw += t_rw
        speedup = t_mutex / t_rw if t_rw > 0 else 0
        marker = "🔥" if speedup > 1.3 else ("✅" if speedup >= 1.0 else "⚠️")
        print(f"  读写锁相对加速比: {speedup:>5.2f}x {marker}")

    print("\n" + "=" * 72)
    print("📊 总体汇总")
    print(f"  Mutex锁总耗时:   {total_mutex:.3f}s")
    print(f"  读写锁总耗时:    {total_rw:.3f}s")
    overall = total_mutex / total_rw if total_rw > 0 else 0
    print(f"  整体加速比:      {overall:.2f}x")
    print("=" * 72)
    print("\n说明：")
    print("  - 纯读取场景：读写锁允许多个读并行，性能应显著优于互斥锁")
    print("  - 读多写少(9:1)：读写锁的优势场景，适合大部分数据库查询")
    print("  - 均衡读写(1:1)：两者性能接近，互斥锁可能略优(锁开销小)")
    print("  - 纯写入场景：读写锁的写独占可能略慢于互斥锁(有额外判断)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="并发跳表性能压测")
    parser.add_argument("-n", "--size", type=int, default=N, help="索引大小")
    parser.add_argument("-o", "--ops", type=int, default=OPS, help="每线程操作数")
    parser.add_argument("-t", "--threads", type=int, default=THREADS, help="线程数")
    args = parser.parse_args()

    N = args.size
    OPS = args.ops
    THREADS = args.threads

    run_all()
