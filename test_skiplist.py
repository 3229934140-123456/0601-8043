"""
并发跳表完整测试套件

包含：
- 基础功能测试（插入、查找、删除、范围查询）
- 范围查询增强测试（返回格式、开闭区间）
- RWSkipList 读写锁版本测试
- 序列化/快照导出恢复测试
- 并发压力测试
- 边界用例测试
"""

import json
import os
import pickle
import tempfile
import threading
import time
import unittest

from skiplist import (
    SkipList,
    RWSkipList,
    RangeMode,
    BoundType,
    create_int_skiplist,
    create_int_rwskiplist,
    create_str_skiplist,
)


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------
def int_less(a, b):
    return a < b


def int_eq(a, b):
    return a == b


def fill_sl(sl, n=100, offset=0, mul=1):
    for i in range(n):
        sl.insert(offset + i, (offset + i) * mul)


# ===========================================================================
# 基础功能测试
# ===========================================================================
class TestSkipListBasic(unittest.TestCase):
    """互斥锁版本 - 基础功能"""

    def test_insert_search(self):
        sl = SkipList(int_less, int_eq)
        fill_sl(sl, 100)

        for i in range(100):
            v, ok = sl.search(i)
            self.assertTrue(ok, f"应找到键 {i}")
            self.assertEqual(v, i * 1, f"键 {i} 值不匹配")

        self.assertEqual(len(sl), 100)

    def test_update_existing_key(self):
        sl = SkipList(int_less, int_eq)
        sl.insert(42, 100)
        self.assertEqual(sl.search(42)[0], 100)

        sl.insert(42, 200)
        self.assertEqual(sl.search(42)[0], 200)
        self.assertEqual(len(sl), 1)

    def test_delete(self):
        sl = SkipList(int_less, int_eq)
        fill_sl(sl, 100)

        for i in range(20, 40):
            self.assertTrue(sl.delete(i), f"应能删除 {i}")

        self.assertEqual(len(sl), 80)

        for i in range(20, 40):
            _, ok = sl.search(i)
            self.assertFalse(ok, f"键 {i} 应已删除")

        for i in range(0, 20):
            v, ok = sl.search(i)
            self.assertTrue(ok)
            self.assertEqual(v, i)

        for i in range(40, 100):
            v, ok = sl.search(i)
            self.assertTrue(ok)
            self.assertEqual(v, i)

    def test_reinsert_after_delete(self):
        sl = SkipList(int_less, int_eq)
        sl.insert(42, 100)
        sl.delete(42)
        self.assertFalse(sl.search(42)[1])

        sl.insert(42, 200)
        v, ok = sl.search(42)
        self.assertTrue(ok)
        self.assertEqual(v, 200)

    def test_clear_and_is_empty(self):
        sl = SkipList(int_less, int_eq)
        self.assertTrue(sl.is_empty())

        fill_sl(sl, 50)
        self.assertFalse(sl.is_empty())
        self.assertEqual(len(sl), 50)

        sl.clear()
        self.assertTrue(sl.is_empty())
        self.assertEqual(len(sl), 0)

    def test_keys_values_items(self):
        sl = SkipList(int_less, int_eq)
        fill_sl(sl, 10)

        self.assertEqual(sl.keys(), list(range(10)))
        self.assertEqual(sl.values(), list(range(10)))
        self.assertEqual(sl.items(), [(i, i) for i in range(10)])

    def test_factory_functions(self):
        sl1 = create_int_skiplist()
        sl1.insert(1, "a")
        self.assertEqual(sl1.search(1)[0], "a")

        sl2 = create_int_rwskiplist()
        sl2.insert(2, "b")
        self.assertEqual(sl2.search(2)[0], "b")

        sl3 = create_str_skiplist()
        sl3.insert("apple", 10)
        self.assertEqual(sl3.search("apple")[0], 10)


# ===========================================================================
# 范围查询增强测试
# ===========================================================================
class TestRangeQueryEnhanced(unittest.TestCase):
    """范围查询：返回格式 + 开闭区间"""

    def setUp(self):
        self.sl = SkipList(int_less, int_eq)
        fill_sl(self.sl, 100)

    # ----- 返回格式 -----
    def test_mode_value(self):
        result = self.sl.range_query(20, 24, mode=RangeMode.VALUE)
        self.assertEqual(result, [20, 21, 22, 23, 24])

    def test_mode_key(self):
        result = self.sl.range_query(20, 24, mode=RangeMode.KEY)
        self.assertEqual(result, [20, 21, 22, 23, 24])

    def test_mode_kv_pair(self):
        result = self.sl.range_query(20, 22, mode=RangeMode.KV_PAIR)
        self.assertEqual(result, [(20, 20), (21, 21), (22, 22)])

    # ----- 开闭区间 -----
    def test_closed_closed(self):
        """[20, 24] 包含两端"""
        result = self.sl.range_query(
            20, 24,
            start_bound=BoundType.CLOSED,
            end_bound=BoundType.CLOSED,
        )
        self.assertEqual(result, [20, 21, 22, 23, 24])

    def test_open_closed(self):
        """(20, 24] 不含左，含右"""
        result = self.sl.range_query(
            20, 24,
            start_bound=BoundType.OPEN,
            end_bound=BoundType.CLOSED,
        )
        self.assertEqual(result, [21, 22, 23, 24])

    def test_closed_open(self):
        """[20, 24) 含左，不含右"""
        result = self.sl.range_query(
            20, 24,
            start_bound=BoundType.CLOSED,
            end_bound=BoundType.OPEN,
        )
        self.assertEqual(result, [20, 21, 22, 23])

    def test_open_open(self):
        """(20, 24) 不含两端"""
        result = self.sl.range_query(
            20, 24,
            start_bound=BoundType.OPEN,
            end_bound=BoundType.OPEN,
        )
        self.assertEqual(result, [21, 22, 23])

    # ----- 价格/时间区间模拟 -----
    def test_price_range_example(self):
        """价格区间查询：(100, 200] 元"""
        sl = SkipList(int_less, int_eq)
        prices = [50, 100, 150, 175, 200, 250]
        for p in prices:
            sl.insert(p, f"商品{p}元")

        in_range = sl.range_query(
            100, 200,
            mode=RangeMode.KV_PAIR,
            start_bound=BoundType.OPEN,
            end_bound=BoundType.CLOSED,
        )
        self.assertEqual(
            in_range,
            [(150, "商品150元"), (175, "商品175元"), (200, "商品200元")],
        )

    def test_hour_range_example(self):
        """时间区间：[9, 18) 上班时间（不含18点后）"""
        sl = SkipList(int_less, int_eq)
        for h in range(24):
            sl.insert(h, f"事件-{h}点")

        work_hours = sl.range_query(
            9, 18,
            start_bound=BoundType.CLOSED,
            end_bound=BoundType.OPEN,
            mode=RangeMode.KEY,
        )
        self.assertEqual(work_hours, list(range(9, 18)))


# ===========================================================================
# 读写锁版本测试
# ===========================================================================
class TestRWSkipList(unittest.TestCase):
    """RWSkipList 读写锁版本 - 基础和并发测试"""

    def test_basic_operations(self):
        sl = RWSkipList(int_less, int_eq)
        fill_sl(sl, 200)

        for i in range(200):
            v, ok = sl.search(i)
            self.assertTrue(ok, f"应找到键 {i}")
            self.assertEqual(v, i)

        self.assertEqual(len(sl), 200)

        for i in range(50, 100):
            self.assertTrue(sl.delete(i))
        self.assertEqual(len(sl), 150)

        result = sl.range_query(0, 49, mode=RangeMode.VALUE)
        self.assertEqual(result, list(range(50)))

    def test_concurrent_read_write(self):
        """读多写少场景下的正确性"""
        sl = RWSkipList(int_less, int_eq)
        for i in range(500):
            sl.insert(i, i)

        errors = []
        barrier = threading.Barrier(8)

        def reader():
            try:
                barrier.wait()
                for _ in range(2000):
                    key = _ % 500
                    _, ok = sl.search(key)
                    if not ok:
                        errors.append(f"缺失键 {key}")
            except Exception as e:
                errors.append(str(e))

        def writer():
            try:
                barrier.wait()
                for i in range(100):
                    sl.insert(500 + i, 500 + i)
            except Exception as e:
                errors.append(str(e))

        threads = []
        for _ in range(6):
            t = threading.Thread(target=reader)
            threads.append(t)
            t.start()
        for _ in range(2):
            t = threading.Thread(target=writer)
            threads.append(t)
            t.start()

        for t in threads:
            t.join(timeout=30)

        self.assertEqual(len(errors), 0, f"并发错误: {errors[:5]}")

    def test_keys_values_items(self):
        sl = RWSkipList(int_less, int_eq)
        fill_sl(sl, 50)
        self.assertEqual(sl.keys(), list(range(50)))
        self.assertEqual(sl.values(), list(range(50)))
        self.assertEqual(sl.items(), [(i, i) for i in range(50)])

    def test_clear(self):
        sl = RWSkipList(int_less, int_eq)
        fill_sl(sl, 100)
        sl.clear()
        self.assertTrue(sl.is_empty())
        self.assertEqual(len(sl), 0)


# ===========================================================================
# 序列化 / 快照测试
# ===========================================================================
class TestSnapshot(unittest.TestCase):
    """快照导出 / 恢复 + 自定义序列化"""

    def test_pickle_roundtrip(self):
        """默认 pickle 序列化"""
        sl = SkipList(int_less, int_eq)
        fill_sl(sl, 500)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".bin") as f:
            path = f.name
        try:
            sl.save_snapshot(path)
            self.assertTrue(os.path.exists(path))

            sl2 = SkipList(int_less, int_eq)
            sl2.load_snapshot(path)

            self.assertEqual(len(sl), len(sl2))
            self.assertEqual(sl.items(), sl2.items())

            for i in range(500):
                v1, ok1 = sl.search(i)
                v2, ok2 = sl2.search(i)
                self.assertTrue(ok1)
                self.assertTrue(ok2)
                self.assertEqual(v1, v2)
        finally:
            if os.path.exists(path):
                os.remove(path)

    def test_json_serializer(self):
        """自定义 JSON 序列化器"""
        sl = SkipList(int_less, int_eq)
        for k in ["apple", "banana", "cherry"]:
            sl.insert(k, ord(k[0]))

        def json_ser(kv_list):
            return json.dumps(kv_list, ensure_ascii=False).encode("utf-8")

        def json_deser(raw):
            return json.loads(raw.decode("utf-8"))

        with tempfile.NamedTemporaryFile(delete=False, suffix=".json") as f:
            path = f.name
        try:
            sl.save_snapshot(path, serializer=json_ser)

            sl2 = SkipList(lambda a, b: a < b, lambda a, b: a == b)
            sl2.load_snapshot(path, deserializer=json_deser)

            self.assertEqual(len(sl), len(sl2))
            self.assertEqual(sl.search("apple")[0], sl2.search("apple")[0])
            self.assertEqual(sl.search("banana")[0], sl2.search("banana")[0])
            self.assertEqual(sl.items(), sl2.items())
        finally:
            if os.path.exists(path):
                os.remove(path)

    def test_rwskiplist_snapshot(self):
        """RWSkipList 的快照"""
        sl = RWSkipList(int_less, int_eq)
        fill_sl(sl, 200)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".bin") as f:
            path = f.name
        try:
            sl.save_snapshot(path)
            sl2 = RWSkipList(int_less, int_eq)
            sl2.load_snapshot(path)
            self.assertEqual(sl.items(), sl2.items())
            self.assertEqual(len(sl), len(sl2))
        finally:
            if os.path.exists(path):
                os.remove(path)

    def test_load_overwrites_existing(self):
        """加载快照应清空原有内容"""
        sl = SkipList(int_less, int_eq)
        fill_sl(sl, 100, offset=0)

        sl2 = SkipList(int_less, int_eq)
        fill_sl(sl2, 50, offset=1000)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".bin") as f:
            path = f.name
        try:
            sl.save_snapshot(path)
            sl2.load_snapshot(path)

            self.assertEqual(len(sl2), 100)
            _, ok = sl2.search(1000)
            self.assertFalse(ok, "原有内容应被覆盖")
        finally:
            if os.path.exists(path):
                os.remove(path)


# ===========================================================================
# 边界用例测试
# ===========================================================================
class TestEdgeCases(unittest.TestCase):
    """边界场景测试"""

    def test_empty_range_query(self):
        """空表范围查询 - 应返回空列表"""
        sl = SkipList(int_less, int_eq)
        self.assertTrue(sl.is_empty())

        for mode in [RangeMode.VALUE, RangeMode.KEY, RangeMode.KV_PAIR]:
            result = sl.range_query(0, 100, mode=mode)
            self.assertEqual(result, [], f"空表查询模式 {mode} 应返回空")

    def test_duplicate_insert_length_unchanged(self):
        """重复插入相同键 - 长度不变，值更新"""
        sl = SkipList(int_less, int_eq)

        sl.insert(42, "第一次")
        self.assertEqual(len(sl), 1)
        self.assertEqual(sl.search(42)[0], "第一次")

        sl.insert(42, "第二次")
        self.assertEqual(len(sl), 1, "重复插入长度应不变")
        self.assertEqual(sl.search(42)[0], "第二次", "值应被更新")

        for i in range(10):
            sl.insert(42, f"第{i+3}次")
        self.assertEqual(len(sl), 1, "多次重复插入长度仍应不变")

    def test_delete_nonexistent_key(self):
        """删除不存在的键 - 应返回 False，不抛异常"""
        sl = SkipList(int_less, int_eq)
        fill_sl(sl, 100)

        self.assertFalse(sl.delete(-1))
        self.assertFalse(sl.delete(999))
        self.assertFalse(sl.delete(10**9))
        self.assertEqual(len(sl), 100, "删除不存在的键不应改变长度")

        sl2 = SkipList(int_less, int_eq)
        self.assertFalse(sl2.delete(42), "空表删除应返回 False")

    def test_start_greater_than_end(self):
        """start > end 的范围查询 - 应返回空列表"""
        sl = SkipList(int_less, int_eq)
        fill_sl(sl, 100)

        result = sl.range_query(80, 20)
        self.assertEqual(result, [], "start > end 应返回空")

        for mode in [RangeMode.VALUE, RangeMode.KEY, RangeMode.KV_PAIR]:
            result = sl.range_query(100, 50, mode=mode)
            self.assertEqual(result, [], f"模式 {mode}: start > end 应返回空")

        # 边界：start == end + 1
        result = sl.range_query(51, 50)
        self.assertEqual(result, [])

    def test_single_element_range(self):
        """start == end 的单元素范围"""
        sl = SkipList(int_less, int_eq)
        fill_sl(sl, 10)

        # 闭区间 [5, 5] 应包含
        result = sl.range_query(5, 5, start_bound=BoundType.CLOSED, end_bound=BoundType.CLOSED)
        self.assertEqual(result, [5])

        # 开区间 (5, 5) 应为空
        result = sl.range_query(5, 5, start_bound=BoundType.OPEN, end_bound=BoundType.OPEN)
        self.assertEqual(result, [])

    def test_deleted_key_not_in_range(self):
        """删除的键不应出现在范围查询中"""
        sl = SkipList(int_less, int_eq)
        fill_sl(sl, 20)

        sl.delete(10)
        sl.delete(15)

        result = sl.range_query(0, 19, mode=RangeMode.KEY)
        self.assertNotIn(10, result)
        self.assertNotIn(15, result)
        self.assertEqual(len(result), 18)

    def test_empty_table_search_and_delete(self):
        """空表的 search / delete"""
        sl = SkipList(int_less, int_eq)
        self.assertTrue(sl.is_empty())

        v, ok = sl.search(999)
        self.assertFalse(ok)
        self.assertIsNone(v)

        self.assertFalse(sl.delete(999))
        self.assertTrue(sl.is_empty())

    def test_snapshot_empty_table(self):
        """空表的快照导出与恢复"""
        sl = SkipList(int_less, int_eq)
        self.assertTrue(sl.is_empty())

        with tempfile.NamedTemporaryFile(delete=False, suffix=".bin") as f:
            path = f.name
        try:
            sl.save_snapshot(path)
            sl2 = SkipList(int_less, int_eq)
            fill_sl(sl2, 50)
            sl2.load_snapshot(path)
            self.assertTrue(sl2.is_empty())
            self.assertEqual(len(sl2), 0)
        finally:
            if os.path.exists(path):
                os.remove(path)


# ===========================================================================
# 并发测试
# ===========================================================================
class TestConcurrent(unittest.TestCase):
    """并发正确性测试"""

    def test_concurrent_insert_mutex(self):
        sl = SkipList(int_less, int_eq)
        goroutines = 10
        per = 500
        barrier = threading.Barrier(goroutines)
        errors = []

        def worker(start):
            try:
                barrier.wait()
                for i in range(per):
                    sl.insert(start + i, start + i)
            except Exception as e:
                errors.append(str(e))

        threads = []
        for g in range(goroutines):
            t = threading.Thread(target=worker, args=(g * per,))
            threads.append(t)
            t.start()

        for t in threads:
            t.join(timeout=30)

        self.assertEqual(len(errors), 0, f"并发插入错误: {errors}")
        self.assertEqual(len(sl), goroutines * per)

        for i in range(goroutines * per):
            v, ok = sl.search(i)
            self.assertTrue(ok, f"应找到键 {i}")
            self.assertEqual(v, i)

    def test_concurrent_delete_mutex(self):
        sl = SkipList(int_less, int_eq)
        total = 500
        fill_sl(sl, total)

        deleters = 5
        counts = [0] * deleters
        barrier = threading.Barrier(deleters)
        errors = []

        def deleter(idx):
            try:
                barrier.wait()
                c = 0
                for i in range(idx, total, deleters):
                    if sl.delete(i):
                        c += 1
                counts[idx] = c
            except Exception as e:
                errors.append(str(e))

        threads = []
        for d in range(deleters):
            t = threading.Thread(target=deleter, args=(d,))
            threads.append(t)
            t.start()
        for t in threads:
            t.join(timeout=30)

        self.assertEqual(len(errors), 0, f"并发删除错误: {errors}")
        self.assertEqual(sum(counts), total)
        self.assertEqual(len(sl), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
