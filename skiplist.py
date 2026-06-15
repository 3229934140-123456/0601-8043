"""
并发跳表有序索引库

提供两种并发版本：
- SkipList: 互斥锁版本，简单可靠，写多读少或均衡场景
- RWSkipList: 读写锁版本，读多写少场景性能更优

功能特性：
- 插入、删除、查找、范围查询
- 范围查询支持：开闭区间、键/值/键值对三种返回格式
- 快照导出/恢复（支持自定义序列化器）
- 线程安全
"""

import json
import pickle
import random
import threading
from enum import Enum
from typing import Generic, TypeVar, Optional, List, Callable, Tuple, Any, Union, Dict

K = TypeVar('K')
V = TypeVar('V')

MAX_LEVEL = 32
P = 0.25


class RangeMode(Enum):
    """范围查询的返回模式"""
    VALUE = "value"       # 只返回值
    KEY = "key"           # 只返回键
    KV_PAIR = "kv_pair"   # 返回 (键, 值) 元组


class BoundType(Enum):
    """区间边界类型"""
    CLOSED = False    # 包含边界
    OPEN = True       # 不包含边界


class Node(Generic[K, V]):
    __slots__ = ('key', 'value', 'tomb', 'forward')

    def __init__(self, key: K, value: V, level: int):
        self.key = key
        self.value = value
        self.tomb = False
        self.forward: List[Optional[Node[K, V]]] = [None] * level


def _make_node_list_copy[K, V](head: Node[K, V]) -> List[Tuple[K, V]]:
    """从Level 0链表拷贝所有有效（key, value）对（假设调用者已持有锁）"""
    result: List[Tuple[K, V]] = []
    curr = head.forward[0]
    while curr is not None:
        if not curr.tomb:
            result.append((curr.key, curr.value))
        curr = curr.forward[0]
    return result


def _populate_from_kv_list[K, V](head: Node[K, V], kv_list: List[Tuple[K, V]],
                                  rand_gen: random.Random) -> Tuple[int, int]:
    """从有序 (key, value) 列表重建跳表结构（假设调用者已持有锁）"""
    if not kv_list:
        return 1, 0

    levels: List[int] = []
    for _ in kv_list:
        level = 1
        while level < MAX_LEVEL and rand_gen.random() < P:
            level += 1
        levels.append(level)

    max_level = max(levels)
    tower: List[Optional[Node[K, V]]] = [head] * max_level

    length = 0
    for idx, (key, value) in enumerate(kv_list):
        node_level = levels[idx]
        node = Node(key, value, node_level)
        for i in range(node_level):
            tower[i].forward[i] = node
            tower[i] = node
        length += 1

    return max_level, length


class SkipList(Generic[K, V]):
    """
    互斥锁版本并发跳表

    所有读写操作使用同一把互斥锁，简单可靠。
    适合写多读少或读写均衡的场景。
    """

    def __init__(self, less: Callable[[K, K], bool], eq: Callable[[K, K], bool]):
        self.head: Node[K, V] = Node(None, None, MAX_LEVEL)
        self.level = 1
        self.length = 0
        self._rand = random.Random(12345)
        self._less = less
        self._eq = eq
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------
    def _random_level(self) -> int:
        level = 1
        while level < MAX_LEVEL and self._rand.random() < P:
            level += 1
        return level

    def _find_nodes(self, key: K) -> Tuple[List[Optional[Node[K, V]]], List[Optional[Node[K, V]]]]:
        preds: List[Optional[Node[K, V]]] = [None] * MAX_LEVEL
        succs: List[Optional[Node[K, V]]] = [None] * MAX_LEVEL

        pred = self.head
        for i in range(MAX_LEVEL - 1, -1, -1):
            curr = pred.forward[i]
            while curr is not None and self._less(curr.key, key):
                pred = curr
                curr = pred.forward[i]
            preds[i] = pred
            succs[i] = curr

        return preds, succs

    def _iter_level0(self) -> List[Tuple[K, V]]:
        return _make_node_list_copy(self.head)

    # ------------------------------------------------------------------
    # 基础操作
    # ------------------------------------------------------------------
    def insert(self, key: K, value: V) -> None:
        with self._lock:
            top_level = self._random_level()
            new_node: Node[K, V] = Node(key, value, top_level)

            preds, succs = self._find_nodes(key)

            if succs[0] is not None and self._eq(succs[0].key, key):
                node = succs[0]
                if node.tomb:
                    node.value = value
                    node.tomb = False
                else:
                    node.value = value
                return

            for i in range(top_level):
                new_node.forward[i] = succs[i]
                preds[i].forward[i] = new_node

            if top_level > self.level:
                self.level = top_level

            self.length += 1

    def delete(self, key: K) -> bool:
        with self._lock:
            preds, succs = self._find_nodes(key)
            target = succs[0]

            if target is None or not self._eq(target.key, key) or target.tomb:
                return False

            target.tomb = True

            for i in range(len(target.forward) - 1, -1, -1):
                preds[i].forward[i] = target.forward[i]

            self.length -= 1

            while self.level > 1 and self.head.forward[self.level - 1] is None:
                self.level -= 1

            return True

    def search(self, key: K) -> Tuple[Optional[V], bool]:
        with self._lock:
            pred = self.head
            for i in range(self.level - 1, -1, -1):
                curr = pred.forward[i]
                while curr is not None and self._less(curr.key, key):
                    pred = curr
                    curr = pred.forward[i]

            curr = pred.forward[0]
            if curr is not None and self._eq(curr.key, key) and not curr.tomb:
                return curr.value, True

            return None, False

    # ------------------------------------------------------------------
    # 范围查询（增强版）
    # ------------------------------------------------------------------
    def range_query(
        self,
        start: K,
        end: K,
        mode: RangeMode = RangeMode.VALUE,
        start_bound: BoundType = BoundType.CLOSED,
        end_bound: BoundType = BoundType.CLOSED,
    ) -> Union[List[V], List[K], List[Tuple[K, V]]]:
        """
        范围查询

        Args:
            start: 起始键
            end: 结束键
            mode: 返回模式 VALUE / KEY / KV_PAIR
            start_bound: 起始边界 CLOSED (包含) / OPEN (不包含)
            end_bound: 结束边界 CLOSED (包含) / OPEN (不包含)

        Returns:
            根据 mode 返回对应列表；若 start > end（按 less 比较），返回空列表
        """
        with self._lock:
            result: List[Any] = []

            if self._less(end, start):
                return result

            pred = self.head
            for i in range(self.level - 1, -1, -1):
                curr = pred.forward[i]
                while curr is not None and self._less(curr.key, start):
                    pred = curr
                    curr = pred.forward[i]

            curr = pred.forward[0]

            while curr is not None:
                if not curr.tomb:
                    key = curr.key

                    if start_bound == BoundType.OPEN:
                        if not self._less(start, key):
                            curr = curr.forward[0]
                            continue

                    if end_bound == BoundType.OPEN:
                        if not self._less(key, end):
                            break
                    else:
                        if self._less(end, key):
                            break

                    if mode == RangeMode.VALUE:
                        result.append(curr.value)
                    elif mode == RangeMode.KEY:
                        result.append(key)
                    else:
                        result.append((key, curr.value))

                curr = curr.forward[0]

            return result

    # ------------------------------------------------------------------
    # 工具方法
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return self.length

    def is_empty(self) -> bool:
        return self.length == 0

    def clear(self) -> None:
        with self._lock:
            self.head = Node(None, None, MAX_LEVEL)
            self.level = 1
            self.length = 0

    def keys(self) -> List[K]:
        with self._lock:
            return [kv[0] for kv in _make_node_list_copy(self.head)]

    def values(self) -> List[V]:
        with self._lock:
            return [kv[1] for kv in _make_node_list_copy(self.head)]

    def items(self) -> List[Tuple[K, V]]:
        with self._lock:
            return _make_node_list_copy(self.head)

    def print(self) -> None:
        for i in range(self.level - 1, -1, -1):
            print(f"Level {i}: ", end="")
            curr = self.head.forward[i]
            while curr is not None:
                tomb_str = "(X)" if curr.tomb else ""
                print(f"{curr.key}{tomb_str} -> ", end="")
                curr = curr.forward[i]
            print("None")

    # ------------------------------------------------------------------
    # 快照 / 序列化
    # ------------------------------------------------------------------
    def to_kv_list(self) -> List[Tuple[K, V]]:
        """导出所有有效 (key, value)，按键升序排列"""
        with self._lock:
            return _make_node_list_copy(self.head)

    def save_snapshot(
        self,
        path: str,
        serializer: Optional[Callable[[List[Tuple[K, V]]], bytes]] = None,
    ) -> None:
        """
        导出快照到文件

        Args:
            path: 文件路径
            serializer: 自定义序列化函数，输入为有序 kv 列表，返回 bytes。
                        默认使用 pickle。
        """
        data = self.to_kv_list()
        if serializer is None:
            raw = pickle.dumps(data)
        else:
            raw = serializer(data)
        with open(path, "wb") as f:
            f.write(raw)

    def load_snapshot(
        self,
        path: str,
        deserializer: Optional[Callable[[bytes], List[Tuple[K, V]]]] = None,
    ) -> None:
        """
        从文件加载快照并重建索引（会清空当前内容）

        Args:
            path: 文件路径
            deserializer: 自定义反序列化函数，输入 bytes，输出有序 kv 列表。
                          默认使用 pickle。
        """
        with open(path, "rb") as f:
            raw = f.read()
        if deserializer is None:
            kv_list: List[Tuple[K, V]] = pickle.loads(raw)
        else:
            kv_list = deserializer(raw)

        with self._lock:
            self.head = Node(None, None, MAX_LEVEL)
            self.level, self.length = _populate_from_kv_list(self.head, kv_list, self._rand)


class RWSkipList(Generic[K, V]):
    """
    读写锁版本并发跳表

    允许多个读操作并行执行，写操作独占锁。
    读多写少场景下性能显著优于互斥锁版本。

    接口与 SkipList 完全一致，可互相替换。
    """

    def __init__(self, less: Callable[[K, K], bool], eq: Callable[[K, K], bool]):
        self.head: Node[K, V] = Node(None, None, MAX_LEVEL)
        self.level = 1
        self.length = 0
        self._rand = random.Random(12345)
        self._less = less
        self._eq = eq
        self._rwlock = threading.RWLock() if hasattr(threading, "RWLock") else _FallbackRWLock()

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------
    def _random_level(self) -> int:
        level = 1
        while level < MAX_LEVEL and self._rand.random() < P:
            level += 1
        return level

    def _find_nodes(self, key: K) -> Tuple[List[Optional[Node[K, V]]], List[Optional[Node[K, V]]]]:
        preds: List[Optional[Node[K, V]]] = [None] * MAX_LEVEL
        succs: List[Optional[Node[K, V]]] = [None] * MAX_LEVEL

        pred = self.head
        for i in range(MAX_LEVEL - 1, -1, -1):
            curr = pred.forward[i]
            while curr is not None and self._less(curr.key, key):
                pred = curr
                curr = pred.forward[i]
            preds[i] = pred
            succs[i] = curr

        return preds, succs

    # ------------------------------------------------------------------
    # 基础操作（写操作 - 独占锁）
    # ------------------------------------------------------------------
    def insert(self, key: K, value: V) -> None:
        with self._rwlock.writer_lock():
            top_level = self._random_level()
            new_node: Node[K, V] = Node(key, value, top_level)

            preds, succs = self._find_nodes(key)

            if succs[0] is not None and self._eq(succs[0].key, key):
                node = succs[0]
                if node.tomb:
                    node.value = value
                    node.tomb = False
                else:
                    node.value = value
                return

            for i in range(top_level):
                new_node.forward[i] = succs[i]
                preds[i].forward[i] = new_node

            if top_level > self.level:
                self.level = top_level

            self.length += 1

    def delete(self, key: K) -> bool:
        with self._rwlock.writer_lock():
            preds, succs = self._find_nodes(key)
            target = succs[0]

            if target is None or not self._eq(target.key, key) or target.tomb:
                return False

            target.tomb = True

            for i in range(len(target.forward) - 1, -1, -1):
                preds[i].forward[i] = target.forward[i]

            self.length -= 1

            while self.level > 1 and self.head.forward[self.level - 1] is None:
                self.level -= 1

            return True

    def clear(self) -> None:
        with self._rwlock.writer_lock():
            self.head = Node(None, None, MAX_LEVEL)
            self.level = 1
            self.length = 0

    def load_snapshot(
        self,
        path: str,
        deserializer: Optional[Callable[[bytes], List[Tuple[K, V]]]] = None,
    ) -> None:
        with open(path, "rb") as f:
            raw = f.read()
        if deserializer is None:
            kv_list: List[Tuple[K, V]] = pickle.loads(raw)
        else:
            kv_list = deserializer(raw)

        with self._rwlock.writer_lock():
            self.head = Node(None, None, MAX_LEVEL)
            self.level, self.length = _populate_from_kv_list(self.head, kv_list, self._rand)

    # ------------------------------------------------------------------
    # 读操作（共享锁）
    # ------------------------------------------------------------------
    def search(self, key: K) -> Tuple[Optional[V], bool]:
        with self._rwlock.reader_lock():
            pred = self.head
            for i in range(self.level - 1, -1, -1):
                curr = pred.forward[i]
                while curr is not None and self._less(curr.key, key):
                    pred = curr
                    curr = pred.forward[i]

            curr = pred.forward[0]
            if curr is not None and self._eq(curr.key, key) and not curr.tomb:
                return curr.value, True

            return None, False

    def range_query(
        self,
        start: K,
        end: K,
        mode: RangeMode = RangeMode.VALUE,
        start_bound: BoundType = BoundType.CLOSED,
        end_bound: BoundType = BoundType.CLOSED,
    ) -> Union[List[V], List[K], List[Tuple[K, V]]]:
        with self._rwlock.reader_lock():
            result: List[Any] = []

            if self._less(end, start):
                return result

            pred = self.head
            for i in range(self.level - 1, -1, -1):
                curr = pred.forward[i]
                while curr is not None and self._less(curr.key, start):
                    pred = curr
                    curr = pred.forward[i]

            curr = pred.forward[0]

            while curr is not None:
                if not curr.tomb:
                    key = curr.key

                    if start_bound == BoundType.OPEN:
                        if not self._less(start, key):
                            curr = curr.forward[0]
                            continue

                    if end_bound == BoundType.OPEN:
                        if not self._less(key, end):
                            break
                    else:
                        if self._less(end, key):
                            break

                    if mode == RangeMode.VALUE:
                        result.append(curr.value)
                    elif mode == RangeMode.KEY:
                        result.append(key)
                    else:
                        result.append((key, curr.value))

                curr = curr.forward[0]

            return result

    # ------------------------------------------------------------------
    # 工具方法
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return self.length

    def is_empty(self) -> bool:
        return self.length == 0

    def keys(self) -> List[K]:
        with self._rwlock.reader_lock():
            return [kv[0] for kv in _make_node_list_copy(self.head)]

    def values(self) -> List[V]:
        with self._rwlock.reader_lock():
            return [kv[1] for kv in _make_node_list_copy(self.head)]

    def items(self) -> List[Tuple[K, V]]:
        with self._rwlock.reader_lock():
            return _make_node_list_copy(self.head)

    def print(self) -> None:
        for i in range(self.level - 1, -1, -1):
            print(f"Level {i}: ", end="")
            curr = self.head.forward[i]
            while curr is not None:
                tomb_str = "(X)" if curr.tomb else ""
                print(f"{curr.key}{tomb_str} -> ", end="")
                curr = curr.forward[i]
            print("None")

    # ------------------------------------------------------------------
    # 快照 / 序列化
    # ------------------------------------------------------------------
    def to_kv_list(self) -> List[Tuple[K, V]]:
        with self._rwlock.reader_lock():
            return _make_node_list_copy(self.head)

    def save_snapshot(
        self,
        path: str,
        serializer: Optional[Callable[[List[Tuple[K, V]]], bytes]] = None,
    ) -> None:
        data = self.to_kv_list()
        if serializer is None:
            raw = pickle.dumps(data)
        else:
            raw = serializer(data)
        with open(path, "wb") as f:
            f.write(raw)


# ----------------------------------------------------------------------
# 回退 RWLock 实现（Python < 3.18 没有 threading.RWLock）
# ----------------------------------------------------------------------
class _FallbackRWLock:
    """简单的读写锁回退实现（写者优先，避免写饥饿）"""

    def __init__(self):
        self._read_ready = threading.Condition(threading.Lock())
        self._readers = 0
        self._writers_waiting = 0
        self._writer_active = False

    def reader_lock(self):
        return _ReaderLockCM(self)

    def writer_lock(self):
        return _WriterLockCM(self)

    def acquire_reader(self):
        with self._read_ready:
            while self._writer_active or self._writers_waiting > 0:
                self._read_ready.wait()
            self._readers += 1

    def release_reader(self):
        with self._read_ready:
            self._readers -= 1
            if self._readers == 0:
                self._read_ready.notify_all()

    def acquire_writer(self):
        with self._read_ready:
            self._writers_waiting += 1
            while self._readers > 0 or self._writer_active:
                self._read_ready.wait()
            self._writers_waiting -= 1
            self._writer_active = True

    def release_writer(self):
        with self._read_ready:
            self._writer_active = False
            self._read_ready.notify_all()


class _ReaderLockCM:
    def __init__(self, rw: _FallbackRWLock):
        self._rw = rw

    def __enter__(self):
        self._rw.acquire_reader()

    def __exit__(self, *args):
        self._rw.release_reader()


class _WriterLockCM:
    def __init__(self, rw: _FallbackRWLock):
        self._rw = rw

    def __enter__(self):
        self._rw.acquire_writer()

    def __exit__(self, *args):
        self._rw.release_writer()


# ----------------------------------------------------------------------
# 便捷工厂
# ----------------------------------------------------------------------
def create_int_skiplist[V]() -> SkipList[int, V]:
    """创建键为 int 的互斥锁跳表"""
    return SkipList[int, V](lambda a, b: a < b, lambda a, b: a == b)


def create_int_rwskiplist[V]() -> RWSkipList[int, V]:
    """创建键为 int 的读写锁跳表"""
    return RWSkipList[int, V](lambda a, b: a < b, lambda a, b: a == b)


def create_str_skiplist[V]() -> SkipList[str, V]:
    """创建键为 str 的互斥锁跳表"""
    return SkipList[str, V](lambda a, b: a < b, lambda a, b: a == b)
