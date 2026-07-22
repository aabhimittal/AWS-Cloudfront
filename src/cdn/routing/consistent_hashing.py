"""
Consistent hashing with bounded loads.
======================================

When a request misses at an edge and we want to route the *fill* to a specific
upstream (say, a designated regional cache that "owns" a given content id), we
need a mapping  content_id -> node  that is:

  * **Deterministic**: the same id always maps to the same node, so that node
    becomes the natural cache owner and its hit ratio for that id climbs.
  * **Stable under churn**: when a node is added or removed (scaling, failure),
    only a *small fraction* of ids should be remapped. A plain `hash(id) % N`
    fails this catastrophically — changing N reshuffles almost every key,
    invalidating nearly the whole cache at once.

**Consistent hashing** solves the stability problem by hashing both nodes and
keys onto the same circular keyspace (a "ring"). A key is owned by the first
node encountered walking clockwise from the key's position. Adding/removing a
node only disturbs the keys between it and its ring-neighbour — O(K/N) keys, not
O(K).

**Virtual nodes.** With one point per node the load is very uneven (some arcs of
the ring are much larger than others). We place many *virtual* points per
physical node so the law of large numbers smooths the distribution. More vnodes
= more even load, at the cost of a bigger ring.

**The novel refinement — bounded loads (Google, 2017).** Even with vnodes, a
sudden hot key or an unlucky hash can overload one node. "Consistent Hashing
with Bounded Loads" adds a hard cap: no node may exceed `(1 + epsilon)` times the
average load. When a key's first-choice node is at capacity, we *keep walking*
the ring to the next node with spare capacity. This preserves consistent
hashing's stability while guaranteeing no node is overwhelmed — a property plain
consistent hashing cannot offer. We implement it in `get_node_bounded`.

           ring position 0 ─────────────────────────────► wraps to 0
                    ●A1        ○key        ●B1     ●A2      ●C1
                     │          └── owned by B1 (next node clockwise)
                     └ if B1 is over its load cap, walk on to A2, then C1…
"""

from __future__ import annotations

import bisect
import hashlib
from typing import Dict, List, Optional


class HashRing:
    """
    A consistent-hash ring over a set of string node ids, with optional
    bounded-load placement.

    Internally the ring is a sorted list of integer hash positions plus a
    parallel map from position -> owning node id. Lookups binary-search the
    sorted positions, giving O(log(V)) routing where V is the number of virtual
    nodes. This is the same structure used by Dynamo, Cassandra, and countless
    CDNs to shard keys across a fleet.
    """

    def __init__(self, virtual_nodes: int = 150) -> None:
        # 150 vnodes per physical node is a common sweet spot: load variance is
        # low while memory stays modest. Higher = smoother but heavier.
        self.virtual_nodes = virtual_nodes

        # Sorted ring positions (ints) and a map from position -> node id.
        self._ring_positions: List[int] = []
        self._position_to_node: Dict[int, str] = {}

        # Set of physical node ids currently on the ring.
        self._nodes: set[str] = set()

    # -- hashing ---------------------------------------------------------------

    @staticmethod
    def _hash(key: str) -> int:
        """
        Map a string to a point on the ring. We use the top 8 bytes of a blake2b
        digest as a 64-bit unsigned integer. blake2b is fast, in the stdlib, and
        distributes uniformly — exactly what a hash ring needs. (MD5 is the
        classic choice in textbooks; blake2b is its modern, faster replacement.)
        """
        digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "big")

    # -- membership ------------------------------------------------------------

    def add_node(self, node_id: str) -> None:
        """
        Place a physical node on the ring by scattering `virtual_nodes` points
        for it. Each virtual point's position is the hash of "node#i". Keeping
        the vnodes deterministic in the node id means the ring is reproducible
        across processes — essential if multiple routers must agree on ownership.
        """
        if node_id in self._nodes:
            return
        self._nodes.add(node_id)
        for i in range(self.virtual_nodes):
            position = self._hash(f"{node_id}#{i}")
            # Collisions are astronomically unlikely with 64-bit hashes, but if
            # one occurs we simply let the later node win that point; correctness
            # is unaffected because ownership is still deterministic.
            self._position_to_node[position] = node_id
            bisect.insort(self._ring_positions, position)

    def remove_node(self, node_id: str) -> None:
        """Remove a node and all its virtual points. Only keys that were owned by
        this node's arcs get remapped — the essence of consistent hashing."""
        if node_id not in self._nodes:
            return
        self._nodes.discard(node_id)
        for i in range(self.virtual_nodes):
            position = self._hash(f"{node_id}#{i}")
            if self._position_to_node.get(position) == node_id:
                del self._position_to_node[position]
                idx = bisect.bisect_left(self._ring_positions, position)
                if (
                    idx < len(self._ring_positions)
                    and self._ring_positions[idx] == position
                ):
                    self._ring_positions.pop(idx)

    @property
    def node_count(self) -> int:
        return len(self._nodes)

    # -- routing ---------------------------------------------------------------

    def get_node(self, key: str) -> Optional[str]:
        """
        Plain consistent-hash lookup: the owner of `key` is the first node
        clockwise from the key's hash position, wrapping around the ring.
        O(log V). Returns None only if the ring is empty.
        """
        if not self._ring_positions:
            return None
        position = self._hash(key)
        # bisect_right finds the first ring point strictly greater than the key.
        idx = bisect.bisect_right(self._ring_positions, position)
        # Wrap around: if we're past the end, the owner is the first point.
        if idx == len(self._ring_positions):
            idx = 0
        return self._position_to_node[self._ring_positions[idx]]

    def get_node_bounded(
        self,
        key: str,
        loads: Dict[str, int],
        total_items: int,
        epsilon: float = 0.25,
    ) -> Optional[str]:
        """
        Bounded-load lookup (Google's algorithm). Walk clockwise from the key's
        position and return the **first node whose current load is below the
        cap**. The cap is:

            capacity = ceil((1 + epsilon) * total_items / number_of_nodes)

        `loads` maps node_id -> how many items it currently owns; the caller
        updates it as it assigns keys (this function is pure w.r.t. `loads` — it
        reads but does not mutate, leaving accounting to the caller so it works
        for both online and batch assignment).

        `epsilon` is the slack: 0.25 means "no node may exceed 125% of average".
        Smaller epsilon = tighter balance but more ring-walking (and, at the
        extreme, failure to place if the fleet is genuinely full).

        Why this matters: it's the difference between "usually balanced" and
        "provably never more than 25% above average, even under an adversarial or
        hot-key workload" — while still remapping only O(K/N) keys on churn.
        """
        if not self._ring_positions:
            return None
        node_count = max(1, len(self._nodes))
        # The per-node cap. We use math on ints to avoid importing math.ceil.
        capacity = ((1 + epsilon) * total_items) / node_count
        cap = int(capacity) + (1 if capacity > int(capacity) else 0)
        cap = max(1, cap)  # every node may hold at least one item

        position = self._hash(key)
        start = bisect.bisect_right(self._ring_positions, position)

        # Walk at most one full loop around the ring looking for spare capacity.
        n = len(self._ring_positions)
        seen_nodes: set[str] = set()
        for step in range(n):
            idx = (start + step) % n
            node = self._position_to_node[self._ring_positions[idx]]
            if node in seen_nodes:
                continue  # already rejected this physical node this pass
            if loads.get(node, 0) < cap:
                return node
            seen_nodes.add(node)
            if len(seen_nodes) >= node_count:
                break  # every physical node is at capacity
        # Everything is full: fall back to plain ownership so we never drop a key.
        return self.get_node(key)

    # -- introspection ---------------------------------------------------------

    def distribution(self, sample_keys: List[str]) -> Dict[str, int]:
        """Given a list of keys, count how many land on each node. Used by tests
        and docs to demonstrate load evenness."""
        counts: Dict[str, int] = {node: 0 for node in self._nodes}
        for key in sample_keys:
            owner = self.get_node(key)
            if owner is not None:
                counts[owner] += 1
        return counts
