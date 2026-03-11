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
"""Edge filtering for the pruned DFG.

Implements Section 3.3 of the SM 1.0 paper: Algorithms 1-3 for
filtering the pruned DFG to retain the best incoming/outgoing edges
and edges above a frequency threshold.
"""
from __future__ import annotations

import math
from collections import deque

from split_miner.bpmn import Node
from split_miner.concurrency import PrunedDFG


class FilteredDFG:
    """A filtered pruned DFG (Algorithm 1).

    Retains best incoming/outgoing edges per node and edges
    above the eta-percentile frequency threshold.

    :param pdfg: The pruned DFG.
    :param eta: The percentile value for filtering (0 to 1).
    """

    def __init__(
        self, pdfg: PrunedDFG, eta: float
    ) -> None:
        """Filter the pruned DFG.

        :param pdfg: The pruned DFG.
        :param eta: The percentile value (0 to 1).
        """
        self.__pdfg: PrunedDFG = pdfg
        self.__sources: set[Node] = pdfg.sources
        self.__sinks: set[Node] = pdfg.sinks
        self.__edges: set[tuple[Node, Node]] = set()
        self.__edge_freq: dict[
            tuple[Node, Node], int
        ] = {}
        self.__filter(eta)

    def __filter(self, eta: float) -> None:
        """Run Algorithm 1 to filter edges.

        :param eta: The percentile value.
        """
        nodes: set[Node] = self.__pdfg.nodes
        sources: set[Node] = self.__sources
        sinks: set[Node] = self.__sinks

        # Initialize capacities and collect max
        # frequencies
        c_f: dict[Node, float] = {}
        c_b: dict[Node, float] = {}
        freq_values: list[int] = []

        for t in nodes:
            c_f[t] = 0.0
            c_b[t] = 0.0
            # Highest frequency of incoming edges
            in_edges: set[tuple[Node, Node]] = (
                self.__pdfg.incoming(t)
            )
            if in_edges:
                f_i: int = max(
                    self.__pdfg.edge_frequency(a, b)
                    for a, b in in_edges
                )
                freq_values.append(f_i)
            # Highest frequency of outgoing edges
            out_edges: set[tuple[Node, Node]] = (
                self.__pdfg.outgoing(t)
            )
            if out_edges:
                f_o: int = max(
                    self.__pdfg.edge_frequency(a, b)
                    for a, b in out_edges
                )
                freq_values.append(f_o)

        for s in sources:
            c_f[s] = math.inf
        for s in sinks:
            c_b[s] = math.inf

        # Compute frequency threshold (eta percentile)
        f_th: float = self.__percentile(
            freq_values, eta
        )

        # Discover best incoming and outgoing edges
        e_i: dict[
            Node, tuple[Node, Node] | None
        ] = dict.fromkeys(nodes)
        e_o: dict[
            Node, tuple[Node, Node] | None
        ] = dict.fromkeys(nodes)
        self.__discover_best_incoming(
            sources, c_f, e_i
        )
        self.__discover_best_outgoing(
            sinks, c_b, e_o
        )

        # Collect best edges into a set for O(1) lookup
        best_edges: set[tuple[Node, Node]] = set()
        for t in nodes:
            if e_i[t] is not None:
                best_edges.add(e_i[t])
            if e_o[t] is not None:
                best_edges.add(e_o[t])

        # Retain best edges and those above threshold
        for edge in self.__pdfg.edges:
            a, b = edge
            freq: int = (
                self.__pdfg.edge_frequency(a, b)
            )
            if edge in best_edges or freq > f_th:
                self.__edges.add(edge)
                self.__edge_freq[edge] = freq

    def __discover_best_incoming(
        self,
        sources: set[Node],
        c_f: dict[Node, float],
        e_i: dict[Node, tuple[Node, Node] | None],
    ) -> None:
        """Algorithm 2: Discover best incoming edges.

        BFS forward from sources, tracking maximum
        capacity paths.

        :param sources: The source nodes.
        :param c_f: The forward capacities map.
        :param e_i: The best incoming edges map.
        """
        nodes: set[Node] = self.__pdfg.nodes
        queue: deque[Node] = deque(sources)
        unexplored: set[Node] = nodes - sources

        while queue:
            p: Node = queue.popleft()
            for edge in self.__pdfg.outgoing(p):
                _, n = edge
                f_e: int = (
                    self.__pdfg.edge_frequency(p, n)
                )
                c_max: float = min(c_f[p], f_e)
                if c_max > c_f[n]:
                    c_f[n] = c_max
                    e_i[n] = edge
                    # Re-explore if previously explored
                    if (n not in queue
                            and n not in unexplored):
                        unexplored.add(n)
                if n in unexplored:
                    unexplored.discard(n)
                    queue.append(n)

    def __discover_best_outgoing(
        self,
        sinks: set[Node],
        c_b: dict[Node, float],
        e_o: dict[Node, tuple[Node, Node] | None],
    ) -> None:
        """Algorithm 3: Discover best outgoing edges.

        BFS backward from sinks, tracking maximum capacity
        paths.

        :param sinks: The sink nodes.
        :param c_b: The backward capacities map.
        :param e_o: The best outgoing edges map.
        """
        nodes: set[Node] = self.__pdfg.nodes
        queue: deque[Node] = deque(sinks)
        unexplored: set[Node] = nodes - sinks

        while queue:
            n: Node = queue.popleft()
            for edge in self.__pdfg.incoming(n):
                p, _ = edge
                f_e: int = (
                    self.__pdfg.edge_frequency(p, n)
                )
                c_max: float = min(c_b[n], f_e)
                if c_max > c_b[p]:
                    c_b[p] = c_max
                    e_o[p] = edge
                    # Re-explore if previously explored
                    if (p not in queue
                            and p not in unexplored):
                        unexplored.add(p)
                if p in unexplored:
                    unexplored.discard(p)
                    queue.append(p)

    @staticmethod
    def __percentile(
        values: list[int], percentile: float
    ) -> float:
        """Compute the percentile of a list of values.

        :param values: The values.
        :param percentile: The percentile (0 to 1).
        :return: The percentile value.
        """
        if not values:
            return 0.0
        sorted_values: list[int] = sorted(values)
        k: float = (
            (len(sorted_values) - 1) * percentile
        )
        f: int = int(k)
        c: int = f + 1
        if c >= len(sorted_values):
            return float(sorted_values[-1])
        return (
            sorted_values[f]
            + (k - f)
            * (sorted_values[c] - sorted_values[f])
        )

    @property
    def nodes(self) -> set[Node]:
        """The set of nodes.

        :return: The nodes.
        """
        return self.__pdfg.nodes

    @property
    def edges(self) -> set[tuple[Node, Node]]:
        """The set of filtered edges.

        :return: The edges.
        """
        return set(self.__edges)

    def edge_frequency(
        self, a: Node, b: Node
    ) -> int:
        """Return the frequency of a filtered edge.

        :param a: The source node.
        :param b: The target node.
        :return: The frequency, or 0 if not present.
        """
        return self.__edge_freq.get((a, b), 0)

    @property
    def sources(self) -> set[Node]:
        """The source nodes.

        :return: The source nodes.
        """
        return set(self.__sources)

    @property
    def sinks(self) -> set[Node]:
        """The sink nodes.

        :return: The sink nodes.
        """
        return set(self.__sinks)

    def is_concurrent(
        self, a: Node, b: Node
    ) -> bool:
        """Check if two nodes are concurrent.

        Delegates to the underlying pruned DFG.

        :param a: The first node.
        :param b: The second node.
        :return: True if a || b.
        """
        return self.__pdfg.is_concurrent(a, b)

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
