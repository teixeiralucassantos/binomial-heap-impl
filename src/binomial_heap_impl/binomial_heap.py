"""Binomial heap - built from scratch - a priority queue whose
defining operation is merging two heaps in O(log n), unlike a
plain binary heap (array-based), which needs O(n) to merge.

## A forest of binomial trees, one per set bit of n

A binomial tree of order k (`B_k`) has exactly `2^k` nodes: a root
whose children are the roots of `B_0`, `B_1`, ..., `B_{k-1}`. A
binomial heap holding n elements is a forest containing exactly one
`B_k` for every bit set in the binary representation of n - the
same reason a binary heap must have exactly n nodes laid out as a
complete tree, generalized to a forest shaped by n's binary digits.

## Merging two heaps is binary addition with carries

Merging two binomial heaps is structurally identical to adding two
binary numbers: walk both root lists together by increasing degree;
where only one heap has a tree of some degree, keep it; where both
do, "link" them (attach the one with the larger root key as a new
child of the other, forming a tree one degree higher) and carry
that result forward exactly like a carry digit in addition. Every
other operation (insert, extract-min, decrease-key, delete) is
built on top of this merge.

## Stable handles across decrease-key's data-swapping bubble-up

`decrease_key` can't move a node through the tree structurally (a
binomial tree's shape is fixed by its degree, so relocating a node
would break the invariant merge and extract-min rely on). Instead
it bubbles the lowered key up by swapping data between a node and
its ancestors. A first version of this returned "the node that now
holds the decreased key" so a caller could update *that one*
handle - but a swap moves data between *two* nodes, so it can just
as easily invalidate a handle some other caller is holding for
whichever ancestor got swapped. The fix: `insert` returns a small
`Handle` wrapper, and every swap during decrease-key also swaps
which handle each involved node points back to - so every
previously issued handle, for either element involved in any
swap, keeps tracking its own logical element correctly, not just
the one decrease_key was called for.
"""

from __future__ import annotations

__all__ = ["BinomialHeap", "Handle"]


class Handle:
    """A stable reference to an inserted element. Always holds
    the current node backing that element, even after
    decrease_key has swapped data (and handles) between nodes."""

    __slots__ = ("node",)

    def __init__(self, node: "_Node") -> None:
        self.node = node

    @property
    def key(self):
        return self.node.key

    @property
    def value(self):
        return self.node.value


class _Node:
    __slots__ = ("key", "value", "degree", "parent", "children", "handle")

    def __init__(self, key, value) -> None:
        self.key = key
        self.value = value
        self.degree = 0
        self.parent: _Node | None = None
        self.children: list[_Node] = []
        self.handle: Handle | None = None


class BinomialHeap:
    """A min-priority-queue supporting O(log n) insert, merge,
    extract-min, decrease-key and delete."""

    def __init__(self) -> None:
        self._roots: list[_Node] = []
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def is_empty(self) -> bool:
        return self._size == 0

    def insert(self, key, value=None) -> Handle:
        node = _Node(key, value)
        handle = Handle(node)
        node.handle = handle
        self._roots = self._merge_root_lists(self._roots, [node])
        self._size += 1
        return handle

    def find_min(self):
        if not self._roots:
            raise IndexError("heap is empty")
        best = min(self._roots, key=lambda node: node.key)
        return best.key, best.value

    def extract_min(self):
        if not self._roots:
            raise IndexError("heap is empty")

        best_index = min(range(len(self._roots)), key=lambda i: self._roots[i].key)
        best = self._roots.pop(best_index)

        for child in best.children:
            child.parent = None
        orphans = list(reversed(best.children))

        self._roots = self._merge_root_lists(self._roots, orphans)
        self._size -= 1
        return best.key, best.value

    def merge(self, other: "BinomialHeap") -> None:
        self._roots = self._merge_root_lists(self._roots, other._roots)
        self._size += other._size
        other._roots = []
        other._size = 0

    def decrease_key(self, handle: Handle, new_key) -> None:
        node = handle.node
        if new_key > node.key:
            raise ValueError("new_key must not be greater than the current key")

        node.key = new_key
        current = node
        parent = current.parent
        while parent is not None and current.key < parent.key:
            current.key, parent.key = parent.key, current.key
            current.value, parent.value = parent.value, current.value
            current.handle, parent.handle = parent.handle, current.handle
            current.handle.node = current
            parent.handle.node = parent
            current = parent
            parent = current.parent

    def delete(self, handle: Handle) -> None:
        self.decrease_key(handle, float("-inf"))
        self.extract_min()

    @staticmethod
    def _link(a: _Node, b: _Node) -> _Node:
        """Makes the larger-keyed of two equal-degree trees a
        child of the other, returning the new root."""
        if b.key < a.key:
            a, b = b, a
        b.parent = a
        a.children.append(b)
        a.degree += 1
        return a

    @classmethod
    def _merge_root_lists(cls, list_a: list[_Node], list_b: list[_Node]) -> list[_Node]:
        # Interleave the two already degree-sorted, degree-unique
        # lists into one ascending list (any one degree can now
        # appear at most twice, back to back, since each input
        # contributes at most one tree of that degree).
        list_a = sorted(list_a, key=lambda node: node.degree)
        list_b = sorted(list_b, key=lambda node: node.degree)
        combined: list[_Node] = []
        i, j = 0, 0
        while i < len(list_a) and j < len(list_b):
            if list_a[i].degree <= list_b[j].degree:
                combined.append(list_a[i])
                i += 1
            else:
                combined.append(list_b[j])
                j += 1
        combined.extend(list_a[i:])
        combined.extend(list_b[j:])

        if not combined:
            return []

        # Walk left to right like binary addition with a carry: two
        # consecutive trees of the same degree get linked into one
        # tree of degree+1, written back in place of the second one
        # so it can combine further with whatever follows - exactly
        # a carry propagating into the next digit. Three consecutive
        # trees of the same degree (one carried in, one already
        # there) are left as one untouched pair plus the earlier one
        # passed through, deferring their merge to the next step.
        result: list[_Node] = []
        index = 0
        n = len(combined)
        while index < n:
            if index + 1 == n or combined[index].degree != combined[index + 1].degree:
                result.append(combined[index])
                index += 1
            elif index + 2 < n and combined[index + 2].degree == combined[index].degree:
                result.append(combined[index])
                index += 1
            else:
                combined[index + 1] = cls._link(combined[index], combined[index + 1])
                index += 1

        return result
