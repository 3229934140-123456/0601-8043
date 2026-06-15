import random
import threading
from typing import Generic, TypeVar, Optional, List, Callable, Tuple

K = TypeVar('K')
V = TypeVar('V')

MAX_LEVEL = 32
P = 0.25


class Node(Generic[K, V]):
    __slots__ = ('key', 'value', 'tomb', 'forward')

    def __init__(self, key: K, value: V, level: int):
        self.key = key
        self.value = value
        self.tomb = False
        self.forward: List[Optional[Node[K, V]]] = [None] * level


class SkipList(Generic[K, V]):
    def __init__(self, less: Callable[[K, K], bool], eq: Callable[[K, K], bool]):
        self.head: Node[K, V] = Node(None, None, MAX_LEVEL)
        self.level = 1
        self.length = 0
        self._rand = random.Random(12345)
        self._less = less
        self._eq = eq
        self._lock = threading.Lock()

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

    def range_query(self, start: K, end: K) -> List[V]:
        with self._lock:
            result: List[V] = []

            pred = self.head
            for i in range(self.level - 1, -1, -1):
                curr = pred.forward[i]
                while curr is not None and self._less(curr.key, start):
                    pred = curr
                    curr = pred.forward[i]

            curr = pred.forward[0]
            while curr is not None and not self._less(end, curr.key):
                if not curr.tomb:
                    result.append(curr.value)
                curr = curr.forward[0]

            return result

    def __len__(self) -> int:
        return self.length

    def print(self) -> None:
        for i in range(self.level - 1, -1, -1):
            print(f"Level {i}: ", end="")
            curr = self.head.forward[i]
            while curr is not None:
                tomb_str = "(X)" if curr.tomb else ""
                print(f"{curr.key}{tomb_str} -> ", end="")
                curr = curr.forward[i]
            print("None")
