"""
CAS无锁跳表理论实现说明

本文件展示了使用CAS（Compare-And-Swap）实现无锁并发跳表的核心思想。
由于Python没有原生的原子指针CAS操作，这里以伪代码和注释形式说明关键算法。
"""

import threading
from typing import Generic, TypeVar, Optional, List, Callable, Tuple
import random

K = TypeVar('K')
V = TypeVar('V')

MAX_LEVEL = 32
P = 0.25


class AtomicMarkableReference:
    """
    原子可标记引用 - 无锁跳表的核心原语
    将指针和一个标记位（tombstone）打包在一个字中，实现原子更新
    这是实现无锁数据结构的关键技术
    """

    def __init__(self, ref=None, mark=False):
        self._packed = (ref, mark)
        self._lock = threading.Lock()

    def load(self):
        with self._lock:
            return self._packed

    def store(self, ref, mark):
        with self._lock:
            self._packed = (ref, mark)

    def compare_and_swap(self, expected_ref, new_ref, expected_mark, new_mark):
        """
        CAS操作：只有当前值等于(expected_ref, expected_mark)时，
        才原子地更新为(new_ref, new_mark)
        """
        with self._lock:
            if self._packed == (expected_ref, expected_mark):
                self._packed = (new_ref, new_mark)
                return True
            return False

    def attempt_mark(self, expected_ref, new_mark):
        with self._lock:
            ref, mark = self._packed
            if ref == expected_ref:
                self._packed = (ref, new_mark)
                return True
            return False


class LockFreeNode(Generic[K, V]):
    """无锁跳表节点"""
    __slots__ = ('key', 'value', 'forward')

    def __init__(self, key: K, value: V, level: int):
        self.key = key
        self.value = value
        # 每个forward指针都是一个AtomicMarkableReference
        # 将指针和删除标记位打包，实现无锁删除
        self.forward: List[AtomicMarkableReference[LockFreeNode[K, V]]] = [
            AtomicMarkableReference() for _ in range(level)
        ]


class LockFreeSkipList(Generic[K, V]):
    """
    CAS无锁跳表 - 理论实现

    核心思想：
    1. 使用AtomicMarkableReference将指针和删除标记打包，避免ABA问题
    2. 自底向上插入，自顶向下删除，保证可见性一致性
    3. 使用"帮助"机制，一个线程发现另一个线程的操作未完成时可以帮助完成
    """

    def __init__(self, less: Callable[[K, K], bool], eq: Callable[[K, K], bool]):
        self.head = LockFreeNode(None, None, MAX_LEVEL)
        self.level = 1
        self._less = less
        self._eq = eq
        self._rand = random.Random()

    def _random_level(self) -> int:
        level = 1
        while level < MAX_LEVEL and self._rand.random() < P:
            level += 1
        return level

    def find(self, key: K, preds, succs, marks) -> bool:
        """
        查找节点，同时清理被标记删除的节点（物理删除）

        关键机制：如果遍历过程中发现某个节点被标记删除，
        就尝试帮助完成物理删除操作，保证后续遍历的正确性
        """
        while True:
            pred = self.head
            valid = True

            for i in range(MAX_LEVEL - 1, -1, -1):
                curr_ref, curr_mark = pred.forward[i].load()

                # 帮助删除已标记的节点
                while curr_mark and curr_ref is not None:
                    succ_ref, succ_mark = curr_ref.forward[i].load()
                    if not pred.forward[i].compare_and_swap(
                        curr_ref, succ_ref, False, False
                    ):
                        valid = False
                        break
                    curr_ref, curr_mark = pred.forward[i].load()

                if not valid:
                    break

                preds[i] = pred
                succs[i] = curr_ref
                marks[i] = curr_mark

                if curr_ref is not None and self._less(curr_ref.key, key):
                    pred = curr_ref
                    i += 1  # 继续在同一层前进

            if valid:
                # 检查第0层的节点
                if succs[0] is not None and self._eq(succs[0].key, key):
                    return not marks[0]
                return False

    def insert(self, key: K, value: V) -> None:
        """
        无锁插入 - 自底向上链接

        关键：从最底层（Level 0）开始，逐层向上链接
        这样保证：
        1. 节点一旦在第0层可见，就是完整可达的
        2. 高层只是"快捷方式"，缺失不影响正确性（可以降级到下层查找）
        3. 避免出现"某层已链接某层未链接"的中间态导致的不一致
        """
        top_level = self._random_level()
        new_node = LockFreeNode(key, value, top_level)

        preds = [None] * MAX_LEVEL
        succs = [None] * MAX_LEVEL
        marks = [False] * MAX_LEVEL

        while True:
            found = self.find(key, preds, succs, marks)

            if found:
                # 键已存在，更新值
                # 注意：value也需要原子更新
                curr = succs[0]
                while curr is not None and self._eq(curr.key, key):
                    curr.value = value  # 实际中需要原子更新
                    return

            # 初始化新节点的forward指针
            for i in range(top_level):
                new_node.forward[i].store(succs[i], False)

            # ========== 关键：自底向上CAS链接 ==========
            # 从Level 0开始，逐层向上链接
            # 这样保证第0层先完成，节点对所有读者可见时一定是"完整的"

            # 先链接第0层 - 这是最关键的一层
            if not preds[0].forward[0].compare_and_swap(
                succs[0], new_node, False, False
            ):
                continue  # CAS失败，重试

            # 再链接高层 - 这些是"快捷方式"，可以容忍短暂的不一致
            for i in range(1, top_level):
                while True:
                    if preds[i].forward[i].compare_and_swap(
                        succs[i], new_node, False, False
                    ):
                        break
                    # 失败了需要重新查找preds和succs
                    self.find(key, preds, succs, marks)

            # 更新跳表的最大层级
            while top_level > self.level:
                # 这里也需要CAS
                break  # 简化处理

            return

    def delete(self, key: K) -> bool:
        """
        无锁删除 - 逻辑删除+物理删除两阶段

        关键：
        1. 先标记tombstone（逻辑删除），这是原子的
        2. 再从高层到底层进行物理删除
        3. 任何线程发现标记的节点都可以帮助完成物理删除
        """
        preds = [None] * MAX_LEVEL
        succs = [None] * MAX_LEVEL
        marks = [False] * MAX_LEVEL

        while True:
            found = self.find(key, preds, succs, marks)

            if not found:
                return False

            victim = succs[0]

            # ========== 阶段1：逻辑删除 - 标记tombstone ==========
            # 从最高层开始标记，避免读者从高层跳过已删除节点
            for i in range(len(victim.forward) - 1, -1, -1):
                ref, mark = victim.forward[i].load()
                while not mark:
                    victim.forward[i].attempt_mark(ref, True)
                    ref, mark = victim.forward[i].load()

            # ========== 阶段2：物理删除 - 从指针链中移除 ==========
            # 从最高层开始删除，这样读者不会从高层跳到已删除节点
            for i in range(len(victim.forward) - 1, -1, -1):
                while True:
                    succ_ref, succ_mark = victim.forward[i].load()
                    if preds[i].forward[i].compare_and_swap(
                        victim, succ_ref, False, False
                    ):
                        break
                    # 失败了重新查找
                    self.find(key, preds, succs, marks)

            return True

    def search(self, key: K) -> Tuple[Optional[V], bool]:
        """
        无锁查找 - 不需要任何锁

        关键：查找过程中遇到标记删除的节点时，
        通过检查第0层的标记位来判断节点是否有效
        """
        pred = self.head
        for i in range(self.level - 1, -1, -1):
            curr_ref, curr_mark = pred.forward[i].load()
            while curr_ref is not None and self._less(curr_ref.key, key):
                pred = curr_ref
                curr_ref, curr_mark = pred.forward[i].load()

        curr_ref, curr_mark = pred.forward[0].load()
        if curr_ref is not None and self._eq(curr_ref.key, key) and not curr_mark:
            return curr_ref.value, True

        return None, False

    def range_query(self, start: K, end: K) -> List[V]:
        """
        范围查询 - 利用第0层是完整有序链表的特性

        关键：范围查询只在第0层进行遍历
        这样即使高层有不一致，第0层的顺序总是正确的
        """
        result = []

        # 先找到起始位置
        pred = self.head
        for i in range(self.level - 1, -1, -1):
            curr_ref, curr_mark = pred.forward[i].load()
            while curr_ref is not None and self._less(curr_ref.key, start):
                pred = curr_ref
                curr_ref, curr_mark = pred.forward[i].load()

        # 在第0层进行范围遍历
        curr_ref, curr_mark = pred.forward[0].load()
        while curr_ref is not None and not self._less(end, curr_ref.key):
            if not curr_mark:
                result.append(curr_ref.value)
            curr_ref, curr_mark = curr_ref.forward[0].load()

        return result


"""
=============================================================================
                    并发控制难点问题详细解答
=============================================================================

问题1：B+树节点分裂时，如何避免读者读到不一致结构？
-----------------------------------------------------------------------------

B+树节点分裂的并发控制难点：

当一个写者正在分裂节点N时，节点N会变成：
    [N]  -->  [N'] + [N'']
原来指向N的父节点指针需要更新。如果此时正好有读者遍历：

1. 不一致结构的风险场景：
   - 写者刚完成分裂，创建了N'和N''，但还没更新父节点指针
   - 读者从父节点读到指向N的指针，而N的状态是"已分裂"
   - 读者遍历到N时，发现它是半分裂状态，数据不完整

2. 解决方案：

   a) 延迟复制 + 版本号（最常用）：
      - 分裂时先完整创建新节点N'和N''，包括所有数据和指针
      - 用一个原子操作更新父节点的指针，从N指向N'
      - 旧节点N保留一段时间（通过RCU或引用计数），等所有读者离开后释放
      - 读者要么看到完整的旧节点N，要么看到完整的新节点N'
      - 不会看到中间状态

   b) 闩锁耦合（Latch Coupling）：
      - 遍历时持有父节点的读锁，获取子节点读锁后才释放父节点锁
      - 分裂时从根到叶持有写锁，保证分裂过程原子性
      - 缺点：锁粒度大，并发性能差

   c) 乐观锁 + 重试：
      - 遍历时不持有锁，记录路径上的节点版本号
      - 到达叶子节点后，验证路径上所有节点的版本号是否变化
      - 如果有变化（说明发生了分裂），重试整个查找过程

   d) B-link树（最经典的并发B+树）：
      - 每个节点增加一个"兄弟指针"（link pointer）
      - 分裂时：
        1. 写者创建新节点N''，将N的后半部分数据移到N''
        2. 原子地将N的兄弟指针设置为N''
        3. 原子地将N的高键（high key）更新为分裂点
        4. 最后将N''插入到父节点中
      - 读者遍历到正在分裂的节点N时：
        1. 发现查找键大于N的高键
        2. 通过兄弟指针继续到N''中查找
        3. 即使父节点还没更新，也能正确遍历
      - 这是B+树并发控制的黄金标准！


问题2：跳表多层指针的更新顺序为何至关重要？
-----------------------------------------------------------------------------

跳表的多层指针结构：

    Level 3: H ----------> 30 -----------> nil
    Level 2: H ----> 10 ----> 30 ----> 50 -> nil
    Level 1: H -> 5 -> 10 -> 20 -> 30 -> 50 -> nil
    Level 0: H ->5->7->10->15->20->25->30->40->50-> nil

插入新节点25（假设随机到level=2）：

需要更新的指针：
- Level 0: 20 -> 25 -> 30
- Level 1: 20 -> 25 -> 30
- Level 2: 20 -> 25 -> 30

更新顺序的重要性：

1. 如果自顶向下更新（错误！）：
   时间线：
   T0: 所有层的指针都是 20 -> 30
   T1: 完成Level 2更新: 20 -> 25 -> 30  ✓
   T2: 完成Level 1更新: 20 -> 25 -> 30  ✓
   T3: Level 0更新中...

   此时读者从Level 2开始查找25：
   - Level 2: H -> 10 -> 20 -> 25  ✓ 找到了25
   - 检查Level 0: 20 -> 30  ✗ 25不在第0层！
   - 出现了"幽灵节点"：高层可见但底层不可见

   更严重的是查找30：
   - Level 2: H -> 10 -> 20 -> 25  ✗ 应该继续到30
   - 但25的Level 0还没链接好，forward[0]可能是nil
   - 读者错误地认为30不存在！

2. 如果自底向上更新（正确！）：
   时间线：
   T0: 所有层的指针都是 20 -> 30
   T1: 完成Level 0更新: 20 -> 25 -> 30  ✓
   T2: 完成Level 1更新: 20 -> 25 -> 30  ✓
   T3: Level 2更新中...

   此时读者从Level 2开始查找25：
   - Level 2: H -> 10 -> 20 -> 30  ✗ 没找到25
   - 降级到Level 1: H -> 10 -> 20 -> 30  ✗ 还是没找到
   - 降级到Level 0: H ->5->7->10->15->20->25->30  ✓ 找到了！
   - 结果正确，只是多走了几层

   查找30：
   - Level 2: H -> 10 -> 20 -> 30  ✓ 直接找到
   - 结果正确

关键结论：
- 第0层是"权威层"，包含所有节点
- 高层只是"快捷方式"，可以缺失但不能错误
- 自底向上更新保证：节点一旦对读者可见（在第0层），就是完整可达的
- 高层的短暂缺失只会影响性能，不会影响正确性


问题3：如何用CAS实现无锁插入时保证节点在所有层级上的可见性一致？
-----------------------------------------------------------------------------

CAS无锁插入的核心挑战：
我们需要在多个内存位置（每层的forward指针）上进行修改，
但CAS只能原子地修改一个位置。如何保证一致性？

解决方案 = 正确的更新顺序 + 标记位 + 帮助机制

详细步骤：

步骤1：节点初始化（私有状态，不可见）
```
new_node = Node(key=25, level=3)
new_node.forward[0] = 30
new_node.forward[1] = 30
new_node.forward[2] = 30
```
此时new_node还没有被任何指针指向，对其他线程不可见。

步骤2：自底向上CAS链接（逐步可见）
```
// Level 0 - 最关键的一层，先完成
CAS(preds[0].forward[0], old=30, new=25)
// 成功后，节点对所有读者可见！

// Level 1 - 快捷方式，后完成
CAS(preds[1].forward[1], old=30, new=25)

// Level 2 - 快捷方式，最后完成
CAS(preds[2].forward[2], old=30, new=25)
```

关键保证：
- 第0层CAS成功后，节点就是"完全有效"的
- 即使高层CAS失败（被其他线程干扰），节点仍然正确可用
- 读者从高层找不到时，会降级到底层，一定能找到

步骤3：处理CAS失败的情况
如果某个CAS失败（比如preds[i]的forward[i]已经被其他线程修改），
我们需要：
1. 重新调用find()获取最新的preds和succs
2. 检查节点是否已经被其他线程插入（避免重复插入）
3. 重新尝试CAS

步骤4：标记位（Markable Reference）防止ABA问题
```
// 将指针和标记位打包在一个64位字中
// 高1位：tombstone标记（是否已删除）
// 低63位：指针
struct MarkablePtr {
    uint64_t marked : 1;
    uint64_t ptr    : 63;
};
```

为什么需要标记位？考虑以下场景：
1. 线程A读取节点X的指针，值为0x12345678
2. 线程B删除节点X，释放内存
3. 线程C分配新节点Y，正好使用0x12345678这块内存
4. 线程A执行CAS(0x12345678, new_ptr)，成功了！
5. 但这是错误的 - 指针指向的已经不是原来的节点了！

标记位解决：
每次删除时将标记位置1，即使内存被重用，标记位不同，CAS也会失败。

步骤5：帮助机制（Help）提高性能
当线程A在find()过程中发现节点X被标记删除，但还没被物理删除时，
线程A可以"帮助"完成物理删除：
```
if curr.marked:
    // 帮助删除这个节点
    CAS(pred.forward[i], curr, curr.next)
```

这样做的好处：
- 避免多个线程重复清理同一个节点
- 提高后续查找的效率
- 减少内存泄漏的时间窗口


整体一致性保证总结：
┌─────────────────────────────────────────────────────────┐
│ 保证可见性一致性的4个关键机制                          │
├─────────────────────────────────────────────────────────┤
│ 1. 自底向上链接                                         │
│    - 第0层先完成，保证节点可见时一定可达               │
│    - 高层后完成，缺失只影响性能不影响正确性             │
│                                                         │
│ 2. 单字原子操作（AtomicMarkableReference）              │
│    - 指针+标记位打包，一次CAS完成状态转换              │
│    - 避免ABA问题和中间可见状态                         │
│                                                         │
│ 3. 逻辑删除两阶段                                       │
│    - 先标记tombstone（原子），再物理删除               │
│    - 任何线程看到标记都可以帮助完成物理删除             │
│                                                         │
│ 4. 第0层权威性                                          │
│    - 所有查询最终都要验证第0层的标记位                 │
│    - 范围查询只使用第0层，保证顺序正确                 │
└─────────────────────────────────────────────────────────┘

性能考虑：
- CAS操作是无锁的，比锁快，但失败重试有开销
- 高并发下，CAS失败率上升，性能可能下降
- 极端情况下可以降级为细粒度锁
- Java的ConcurrentSkipListMap就是这种无锁实现的工业级例子
"""
