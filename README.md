# binomial-heap-impl

A binomial heap - built entirely from scratch - a priority queue
whose defining operation is merging two heaps in O(log n), unlike
a plain binary heap (array-based), which needs O(n) to merge.

## Decisions worth knowing

- **A forest of binomial trees, one per set bit of n**: a
  binomial tree of order k (`B_k`) has exactly `2^k` nodes; a heap
  of n elements holds exactly one `B_k` for every bit set in n's
  binary representation.
- **Merging is binary addition with carries**: walking both root
  lists by increasing degree, two trees of the same degree get
  "linked" (the larger-keyed root becomes a child of the smaller)
  into one tree one degree higher - exactly a carry digit.
- **A real bug, found by stress testing**: `decrease_key` bubbles a
  lowered key up by swapping data between a node and its
  ancestors (the tree's shape can't be rearranged without breaking
  the binomial-tree invariant merge relies on). A first version
  returned "the node that now holds the key" so the caller could
  update *that* handle - but a swap moves data between *two*
  nodes, so any other handle pointing at whichever ancestor was
  swapped silently broke too. Fixed with a `Handle` wrapper that
  the heap updates for *both* nodes on every swap, so every
  previously issued handle keeps tracking its own element
  correctly, not just the one `decrease_key` was called on.

## Usage

```python
from binomial_heap_impl import BinomialHeap

heap = BinomialHeap()
a = heap.insert(10, "task-a")
b = heap.insert(20, "task-b")
heap.decrease_key(b, 5)     # task-b now has priority 5
heap.extract_min()          # (5, "task-b")

other = BinomialHeap()
other.insert(3, "task-c")
heap.merge(other)            # O(log n), not O(n)
```

## Tests

`pytest` (10 tests) plus an end-to-end demo: merging two task
shards, a Dijkstra-style decrease-key scenario with multiple
handles, and 100 random insert/extract sequences checked against
sorted order.

- `test_decrease_key_keeps_other_handles_valid_after_a_swap` is
  the test built directly around the bug above - verifying every
  handle, not just the one decrease_key was called on, still
  reports its own correct value after a swap passes through it.
- `test_many_random_insert_extract_sequences_match_sorted_order`
  is the broadest correctness check - the full extraction order
  must match `sorted()`, exercising the merge-with-carry splice
  logic across many tree-degree collisions.

## Known limitations

- `decrease_key` and `delete` require the `Handle` object
  `insert()` returned, not a raw key or value - there's no way to
  look up a handle by value after the fact.
- No iteration or peek-at-k-th-smallest beyond `find_min`.
