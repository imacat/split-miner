# Split Miner - BPMN process discovery from event logs.
# Authors:
#   imacat@mail.imacat.idv.tw (imacat), 2026/3/12
# AI assistance: Claude Code (Anthropic)

# Copyright (c) 2026 imacat.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied.  See the License for the specific language governing
# permissions and limitations under the License.
"""Refined concurrency discovery (SM 2.0, Equation 5).

Uses activity lifecycle overlap to discover true concurrency:
two activities A and B are concurrent iff
2·|A⊓B| / (|A|+|B|) >= epsilon, where |A⊓B| is the total
number of observations of overlapping lifecycles of A and B,
and |A| is the total number of complete lifecycle
observations of A, i.e. a start event matched by its end
event.  Every execution counts, including repeated
executions within a single trace.

Reference:
    Augusto, A., Dumas, M., & La Rosa, M. (2021).
    Automated Discovery of Process Models with True
    Concurrency and Inclusive Choices. Section 3.2,
    Equation 5.
"""
from __future__ import annotations

from split_miner.bpmn import Node
from split_miner.refined_dfg import (
    RefinedDirectlyFollowsGraph,
)


def _canonical_pair(
    a: Node, b: Node
) -> tuple[Node, Node]:
    """Return the pair in canonical order.

    Ensures (A, B) and (B, A) map to the same
    canonical tuple, preventing double-counting.

    :param a: First node.
    :param b: Second node.
    :return: The canonical pair.
    """
    key_a: tuple[str, str] = (
        type(a).__name__, a.node_id
    )
    key_b: tuple[str, str] = (
        type(b).__name__, b.node_id
    )
    if key_a <= key_b:
        return (a, b)
    return (b, a)


class RefinedPrunedDFG:
    """A pruned DFG using lifecycle-based concurrency.

    Uses Equation 5 from the SM 2.0 paper to detect
    true concurrency via overlapping activity lifecycles,
    counting every complete lifecycle observation, then
    prunes edges between concurrent activities.

    :param dfg: The refined DFG.
    :param traces: The lifecycle traces.
    :param epsilon: The concurrency threshold (0 to 1).
    """

    def __init__(
        self,
        dfg: RefinedDirectlyFollowsGraph,
        traces: dict[
            tuple[tuple[Node, str], ...], int
        ],
        epsilon: float,
    ) -> None:
        """Build a pruned DFG with lifecycle concurrency.

        :param dfg: The refined DFG.
        :param traces: The lifecycle traces.
        :param epsilon: The concurrency threshold.
        """
        self.__dfg: RefinedDirectlyFollowsGraph = dfg
        self.__concurrent: set[
            tuple[Node, Node]
        ] = set()
        self.__edges: set[tuple[Node, Node]] = set()
        self.__edge_freq: dict[
            tuple[Node, Node], int
        ] = {}
        self.__discover_concurrency(traces, epsilon)
        self.__build_pruned_edges()

    def __discover_concurrency(
        self,
        traces: dict[
            tuple[tuple[Node, str], ...], int
        ],
        epsilon: float,
    ) -> None:
        """Discover concurrency via lifecycle overlap.

        Applies Equation 5: two activities are concurrent
        iff 2·|A⊓B| / (|A|+|B|) >= epsilon, where |A⊓B|
        is the total number of observations of overlapping
        lifecycles of A and B, and |A| and |B| are the
        total numbers of complete lifecycle observations
        of A and of B.

        :param traces: The lifecycle traces.
        :param epsilon: The concurrency threshold.
        """
        # Count overlaps and activity occurrences.
        overlap_count: dict[
            tuple[Node, Node], int
        ] = {}
        activity_count: dict[Node, int] = {}
        for trace, count in traces.items():
            self.__count_overlaps_in_trace(
                trace, count,
                overlap_count, activity_count,
            )
        # Apply Equation 5 for each pair.
        nodes: list[Node] = sorted(
            self.__dfg.nodes,
            key=lambda n: (
                type(n).__name__, n.node_id
            ),
        )
        for i, a in enumerate(nodes):
            for b in nodes[i + 1:]:
                pair: tuple[Node, Node] = (
                    _canonical_pair(a, b)
                )
                ab_overlap: int = (
                    overlap_count.get(pair, 0)
                )
                a_count: int = activity_count.get(
                    a, 0
                )
                b_count: int = activity_count.get(
                    b, 0
                )
                if a_count + b_count == 0:
                    continue
                ratio: float = (
                    2.0 * ab_overlap
                    / (a_count + b_count)
                )
                if ratio >= epsilon:
                    self.__concurrent.add((a, b))
                    self.__concurrent.add((b, a))

    @staticmethod
    def __count_overlaps_in_trace(
        trace: tuple[tuple[Node, str], ...],
        count: int,
        overlap_count: dict[
            tuple[Node, Node], int
        ],
        activity_count: dict[Node, int],
    ) -> None:
        """Count lifecycle overlaps in a single trace.

        Every complete lifecycle, i.e. a start event
        matched by its end event, counts as one activity
        observation.  Every pair of complete lifecycles of
        two distinct activities that overlap in time
        counts as one overlap observation.

        :param trace: The lifecycle trace.
        :param count: The trace frequency.
        :param overlap_count: Accumulated overlap counts
            (mutated).
        :param activity_count: Accumulated activity
            counts (mutated).
        """
        # Lifecycles started but not yet ended, per
        # activity, in start order.
        active: dict[Node, list[int]] = {}
        # Lifecycles matched by their end event.
        complete: set[int] = set()
        # Overlapping lifecycle pairs, to be counted
        # once both lifecycles are complete.
        overlapped: list[
            tuple[tuple[Node, Node], int, int]
        ] = []
        next_id: int = 0
        for node, lifecycle in trace:
            if lifecycle == "start":
                started: int = next_id
                next_id += 1
                # This lifecycle overlaps with all
                # currently active lifecycles.
                for other, ids in active.items():
                    if other == node:
                        continue
                    pair: tuple[Node, Node] = (
                        _canonical_pair(other, node)
                    )
                    for other_id in ids:
                        overlapped.append(
                            (pair, other_id, started)
                        )
                active.setdefault(node, []).append(
                    started
                )
            elif lifecycle == "end":
                pending: list[int] = active.get(
                    node, []
                )
                if not pending:
                    continue
                complete.add(pending.pop(0))
                activity_count[node] = (
                    activity_count.get(node, 0)
                    + count
                )
        for pair, first, second in overlapped:
            if (
                first not in complete
                or second not in complete
            ):
                continue
            overlap_count[pair] = (
                overlap_count.get(pair, 0) + count
            )

    def __build_pruned_edges(self) -> None:
        """Build the pruned edge set.

        Remove edges between concurrent activities.
        For non-concurrent bidirectional pairs, remove
        the less frequent edge.
        """
        for a, b in self.__dfg.edges:
            freq: int = self.__dfg.df_frequency(a, b)
            if (a, b) in self.__concurrent:
                continue
            if (b, a) in self.__dfg.edges:
                rev_freq: int = (
                    self.__dfg.df_frequency(b, a)
                )
                if freq < rev_freq:
                    continue
            self.__edges.add((a, b))
            self.__edge_freq[(a, b)] = freq

    @property
    def nodes(self) -> set[Node]:
        """The set of nodes.

        :return: The nodes.
        """
        return self.__dfg.nodes

    @property
    def edges(self) -> set[tuple[Node, Node]]:
        """The set of pruned edges.

        :return: The edges.
        """
        return set(self.__edges)

    def edge_frequency(
        self, a: Node, b: Node
    ) -> int:
        """Return the frequency of a pruned edge.

        :param a: The source node.
        :param b: The target node.
        :return: The frequency, or 0 if not present.
        """
        return self.__edge_freq.get((a, b), 0)

    def is_concurrent(
        self, a: Node, b: Node
    ) -> bool:
        """Check if two nodes are concurrent.

        :param a: The first node.
        :param b: The second node.
        :return: True if a || b.
        """
        return (a, b) in self.__concurrent

    @property
    def concurrent_pairs(
        self,
    ) -> set[tuple[Node, Node]]:
        """The set of concurrent pairs (both directions).

        :return: The concurrent pairs.
        """
        return set(self.__concurrent)

    @property
    def sources(self) -> set[Node]:
        """The source nodes.

        :return: The source nodes.
        """
        return self.__dfg.sources

    @property
    def sinks(self) -> set[Node]:
        """The sink nodes.

        :return: The sink nodes.
        """
        return self.__dfg.sinks

    def outgoing(
        self, node: Node
    ) -> set[tuple[Node, Node]]:
        """Return the outgoing edges of a node.

        :param node: The node.
        :return: The outgoing edges.
        """
        return {
            (a, b) for (a, b) in self.__edges
            if a == node
        }

    def incoming(
        self, node: Node
    ) -> set[tuple[Node, Node]]:
        """Return the incoming edges of a node.

        :param node: The node.
        :return: The incoming edges.
        """
        return {
            (a, b) for (a, b) in self.__edges
            if b == node
        }
