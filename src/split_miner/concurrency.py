# Split Miner - BPMN process discovery from event logs.
# Authors:
#   imacat@mail.imacat.idv.tw (imacat), 2026/3/10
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
"""Concurrency discovery and pruned DFG construction.

Implements Section 3.2 of the SM 1.0 paper: concurrency detection
using Conditions 3-5, and pruned DFG construction (Definition 5).
"""
from __future__ import annotations

from split_miner.bpmn import Node
from split_miner.dfg import DirectlyFollowsGraph


class PrunedDFG:
    """A Pruned Directly-Follows Graph (Definition 5).

    Removes edges between concurrent tasks and the less frequent
    edge of infrequent pairs.

    :param dfg: The original DFG.
    :param epsilon: The concurrency threshold (0 to 1).
    """

    def __init__(
        self, dfg: DirectlyFollowsGraph, epsilon: float
    ) -> None:
        """Build a pruned DFG by detecting concurrency.

        :param dfg: The original DFG.
        :param epsilon: The concurrency threshold.
        """
        self.__dfg: DirectlyFollowsGraph = dfg
        self.__epsilon: float = epsilon
        self.__concurrent: set[
            tuple[Node, Node]
        ] = set()
        self.__edges: set[tuple[Node, Node]] = set()
        self.__edge_freq: dict[
            tuple[Node, Node], int
        ] = {}
        self.__discover_concurrency()
        self.__build_pruned_edges()

    def __discover_concurrency(self) -> None:
        """Discover concurrency relations per Conditions 3-5.

        Two tasks a and b are concurrent (a || b) iff:
        - Condition 3: |a -> b| > 0 and |b -> a| > 0
        - Condition 4: |a <-> b| + |b <-> a| = 0
        - Condition 5: ||a->b| - |b->a|| / (|a->b| + |b->a|)
          <= epsilon (the paper writes ``< ε`` but its
          example requires ``<=``)
        """
        self_loops: set[Node] = self.__dfg.self_loops
        nodes: list[Node] = sorted(
            self.__dfg.nodes,
            key=lambda n: (
                type(n).__name__, n.node_id
            ),
        )
        for i, a in enumerate(nodes):
            # Skip self-loop nodes (footnote 5: "We favor
            # self-loops over concurrency")
            if a in self_loops:
                continue
            for b in nodes[i + 1:]:
                if b in self_loops:
                    continue
                ab: int = self.__dfg.df_frequency(a, b)
                ba: int = self.__dfg.df_frequency(b, a)
                # Condition 3
                if ab <= 0 or ba <= 0:
                    continue
                # Condition 4
                sl_ab: int = (
                    self.__dfg.sl_frequency(a, b)
                )
                sl_ba: int = (
                    self.__dfg.sl_frequency(b, a)
                )
                if sl_ab + sl_ba != 0:
                    continue
                # Condition 5
                ratio: float = (
                    abs(ab - ba) / (ab + ba)
                )
                if ratio <= self.__epsilon:
                    self.__concurrent.add((a, b))
                    self.__concurrent.add((b, a))

    def __build_pruned_edges(self) -> None:
        """Build the pruned edge set per Definition 5.

        For concurrent pairs, remove both edges.
        For non-concurrent pairs with both directions, remove
        the less frequent edge.
        """
        for a, b in self.__dfg.edges:
            freq: int = self.__dfg.df_frequency(a, b)
            if (a, b) in self.__concurrent:
                # Remove edges between concurrent tasks
                continue
            if (b, a) in self.__dfg.edges:
                rev_freq: int = (
                    self.__dfg.df_frequency(b, a)
                )
                if freq < rev_freq:
                    # Remove the less frequent edge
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
        :return: The frequency, or 0 if edge not present.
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
        """The source nodes (first task of each trace).

        :return: The source nodes.
        """
        return self.__dfg.sources

    @property
    def sinks(self) -> set[Node]:
        """The sink nodes (last task of each trace).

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
