import random

import pytest

from binomial_heap_impl import BinomialHeap


class TestBinomialHeap:
    def test_extract_min_on_an_empty_heap_raises(self):
        heap = BinomialHeap()
        with pytest.raises(IndexError):
            heap.extract_min()

    def test_insert_and_extract_in_sorted_order(self):
        heap = BinomialHeap()
        for v in [5, 1, 8, 3, 9, 2]:
            heap.insert(v)

        extracted = [heap.extract_min()[0] for _ in range(6)]
        assert extracted == sorted([5, 1, 8, 3, 9, 2])

    def test_values_are_preserved_alongside_keys(self):
        heap = BinomialHeap()
        heap.insert(3, "three")
        heap.insert(1, "one")
        assert heap.extract_min() == (1, "one")
        assert heap.extract_min() == (3, "three")

    def test_merge_combines_both_heaps(self):
        heap_a = BinomialHeap()
        heap_b = BinomialHeap()
        for v in [5, 1, 8]:
            heap_a.insert(v)
        for v in [3, 9, 2]:
            heap_b.insert(v)

        heap_a.merge(heap_b)
        assert len(heap_a) == 6
        assert len(heap_b) == 0

        extracted = [heap_a.extract_min()[0] for _ in range(6)]
        assert extracted == sorted([5, 1, 8, 3, 9, 2])

    def test_decrease_key_moves_an_element_to_the_front(self):
        heap = BinomialHeap()
        handles = [heap.insert(v) for v in [10, 20, 30, 40]]
        heap.decrease_key(handles[3], 1)
        assert heap.find_min() == (1, None)

    def test_decrease_key_rejects_a_larger_key(self):
        heap = BinomialHeap()
        handle = heap.insert(10)
        with pytest.raises(ValueError):
            heap.decrease_key(handle, 20)

    def test_delete_removes_exactly_that_element(self):
        heap = BinomialHeap()
        handles = [heap.insert(v) for v in [5, 1, 8, 3]]
        heap.delete(handles[2])
        extracted = [heap.extract_min()[0] for _ in range(3)]
        assert extracted == [1, 3, 5]

    def test_decrease_key_keeps_other_handles_valid_after_a_swap(self):
        """The core bug this project's design is built around:
        decrease_key bubbles a key up by swapping data between
        nodes, which can move a DIFFERENT element's data into a
        node some other caller holds a handle for. Handles must
        stay correct for every element, not just the one
        decrease_key was called on."""
        heap = BinomialHeap()
        handles = [heap.insert(v) for v in [50, 40, 30, 20, 10]]
        # decreasing the last one bubbles it past several ancestors
        heap.decrease_key(handles[4], -100)
        # every other handle must still report its own original value
        assert [h.key for h in handles] == [50, 40, 30, 20, -100]


class TestRandomStressAgainstSorting:
    def test_many_random_insert_extract_sequences_match_sorted_order(self):
        """The core correctness property: extracting everything
        from the heap must yield the sorted order of whatever was
        inserted - exactly what the merge-with-carry splice logic
        must preserve regardless of how many trees of the same
        degree collide."""
        rng = random.Random(0)
        for _ in range(200):
            n = rng.randint(0, 50)
            values = [rng.randint(-100, 100) for _ in range(n)]
            heap = BinomialHeap()
            for v in values:
                heap.insert(v)

            assert len(heap) == n
            extracted = [heap.extract_min()[0] for _ in range(n)]
            assert extracted == sorted(values)

    def test_many_random_decrease_key_and_delete_sequences_stay_consistent(self):
        rng = random.Random(1)
        for _ in range(100):
            n = rng.randint(1, 30)
            values = [rng.randint(-100, 100) for _ in range(n)]
            heap = BinomialHeap()
            handles = [heap.insert(v) for v in values]

            expected = list(values)
            for _ in range(rng.randint(0, n)):
                idx = rng.randrange(n)
                new_key = expected[idx] - rng.randint(1, 50)
                heap.decrease_key(handles[idx], new_key)
                expected[idx] = new_key

            deleted = set()
            for _ in range(rng.randint(0, n // 2)):
                remaining = [i for i in range(n) if i not in deleted]
                if not remaining:
                    break
                idx = rng.choice(remaining)
                heap.delete(handles[idx])
                deleted.add(idx)

            remaining_expected = sorted(expected[i] for i in range(n) if i not in deleted)
            extracted = [heap.extract_min()[0] for _ in range(len(remaining_expected))]
            assert extracted == remaining_expected
