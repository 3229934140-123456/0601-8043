import threading
import time
import unittest
from skiplist import SkipList


def int_less(a, b):
    return a < b


def int_eq(a, b):
    return a == b


class TestSkipListBasic(unittest.TestCase):
    def test_insert_search(self):
        sl = SkipList(int_less, int_eq)
        for i in range(100):
            sl.insert(i, i * 10)

        for i in range(100):
            v, ok = sl.search(i)
            self.assertTrue(ok, f"should find key {i}")
            self.assertEqual(v, i * 10, f"value mismatch for key {i}")

        self.assertEqual(len(sl), 100)

    def test_range_query(self):
        sl = SkipList(int_less, int_eq)
        for i in range(100):
            sl.insert(i, i)

        result = sl.range_query(20, 40)
        self.assertEqual(len(result), 21)

        for i, v in enumerate(result):
            self.assertEqual(v, i + 20)

    def test_delete(self):
        sl = SkipList(int_less, int_eq)
        for i in range(100):
            sl.insert(i, i)

        for i in range(20, 40):
            self.assertTrue(sl.delete(i), f"should delete key {i}")

        self.assertEqual(len(sl), 80)

        for i in range(20, 40):
            _, ok = sl.search(i)
            self.assertFalse(ok, f"key {i} should be deleted")

        for i in range(0, 20):
            v, ok = sl.search(i)
            self.assertTrue(ok)
            self.assertEqual(v, i)

        for i in range(40, 100):
            v, ok = sl.search(i)
            self.assertTrue(ok)
            self.assertEqual(v, i)

    def test_update_existing_key(self):
        sl = SkipList(int_less, int_eq)
        sl.insert(42, 100)
        v, ok = sl.search(42)
        self.assertTrue(ok)
        self.assertEqual(v, 100)

        sl.insert(42, 200)
        v, ok = sl.search(42)
        self.assertTrue(ok)
        self.assertEqual(v, 200)
        self.assertEqual(len(sl), 1)

    def test_reinsert_after_delete(self):
        sl = SkipList(int_less, int_eq)
        sl.insert(42, 100)
        sl.delete(42)

        _, ok = sl.search(42)
        self.assertFalse(ok)

        sl.insert(42, 200)
        v, ok = sl.search(42)
        self.assertTrue(ok)
        self.assertEqual(v, 200)


class TestSkipListConcurrent(unittest.TestCase):
    def test_concurrent_insert(self):
        sl = SkipList(int_less, int_eq)
        goroutines = 10
        per_goroutine = 1000

        errors = []
        barrier = threading.Barrier(goroutines)

        def worker(start):
            try:
                barrier.wait()
                for i in range(per_goroutine):
                    sl.insert(start + i, start + i)
            except Exception as e:
                errors.append(e)

        threads = []
        for g in range(goroutines):
            start = g * per_goroutine
            t = threading.Thread(target=worker, args=(start,))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        self.assertEqual(len(errors), 0, f"errors during insert: {errors}")

        expected = goroutines * per_goroutine
        self.assertEqual(len(sl), expected)

        for i in range(expected):
            v, ok = sl.search(i)
            self.assertTrue(ok, f"should find key {i}")
            self.assertEqual(v, i)

    def test_concurrent_read_write(self):
        sl = SkipList(int_less, int_eq)
        for i in range(1000):
            sl.insert(i, i)

        readers = 5
        writers = 3
        operations = 500

        read_errors = []
        write_errors = []
        barrier = threading.Barrier(readers + writers)

        def reader():
            try:
                barrier.wait()
                for i in range(operations):
                    key = i % 1000
                    _, ok = sl.search(key)
                    if not ok:
                        read_errors.append(key)
            except Exception as e:
                read_errors.append(e)

        def writer(writer_id):
            try:
                barrier.wait()
                offset = 1000 + writer_id * operations
                for i in range(operations):
                    sl.insert(offset + i, offset + i)
            except Exception as e:
                write_errors.append(e)

        threads = []
        for r in range(readers):
            t = threading.Thread(target=reader)
            threads.append(t)
            t.start()

        for w in range(writers):
            t = threading.Thread(target=writer, args=(w,))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        self.assertEqual(len(read_errors), 0, f"read errors: {len(read_errors)}")
        self.assertEqual(len(write_errors), 0, f"write errors: {len(write_errors)}")

    def test_concurrent_delete(self):
        sl = SkipList(int_less, int_eq)
        total = 1000
        for i in range(total):
            sl.insert(i, i)

        deleters = 5
        deleted_count = [0] * deleters
        errors = []
        barrier = threading.Barrier(deleters)

        def deleter(deleter_id):
            try:
                barrier.wait()
                count = 0
                for i in range(deleter_id, total, deleters):
                    if sl.delete(i):
                        count += 1
                deleted_count[deleter_id] = count
            except Exception as e:
                errors.append(e)

        threads = []
        for d in range(deleters):
            t = threading.Thread(target=deleter, args=(d,))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        self.assertEqual(len(errors), 0, f"errors: {errors}")
        self.assertEqual(sum(deleted_count), total)
        self.assertEqual(len(sl), 0)

    def test_mixed_concurrent_operations(self):
        sl = SkipList(int_less, int_eq)
        goroutines = 8
        ops_per_goroutine = 1000

        insert_count = [0]
        delete_count = [0]
        search_count = [0]
        errors = []
        barrier = threading.Barrier(goroutines)
        count_lock = threading.Lock()

        def worker(worker_id):
            try:
                barrier.wait()
                local_inserts = 0
                local_deletes = 0
                local_searches = 0

                for i in range(ops_per_goroutine):
                    key = (worker_id * ops_per_goroutine + i) % 2000
                    op = i % 3

                    if op == 0:
                        sl.insert(key, key * 10)
                        local_inserts += 1
                    elif op == 1:
                        sl.delete(key)
                        local_deletes += 1
                    else:
                        sl.search(key)
                        local_searches += 1

                with count_lock:
                    insert_count[0] += local_inserts
                    delete_count[0] += local_deletes
                    search_count[0] += local_searches
            except Exception as e:
                errors.append(e)

        threads = []
        for g in range(goroutines):
            t = threading.Thread(target=worker, args=(g,))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        self.assertEqual(len(errors), 0, f"errors: {errors}")

        print(f"Inserts: {insert_count[0]}, Deletes: {delete_count[0]}, "
              f"Searches: {search_count[0]}, Final Len: {len(sl)}")

        range_result = sl.range_query(0, 1999)
        print(f"Range query returned {len(range_result)} elements")

        for i in range(1, len(range_result)):
            self.assertGreaterEqual(range_result[i], range_result[i - 1],
                                    "range result should be sorted")


if __name__ == '__main__':
    unittest.main(verbosity=2)
