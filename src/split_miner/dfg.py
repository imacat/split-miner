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
"""Directly-Follows Graph construction and loop detection.

Implements Section 3.1 of the SM 1.0 paper: DFG construction from
an event log, self-loop detection, and short-loop detection
(Definitions 2-4, Conditions 1-2).
"""
from __future__ import annotations

from split_miner.bpmn import Node


class DirectlyFollowsGraph:
    """A Directly-Follows Graph with frequency annotations.

    Built from an event log per Definition 3 in the SM 1.0 paper.
    Each node is a Node object, and each edge has a
    directly-follows frequency.

    :param traces: The event log as a dict mapping each
        trace (tuple of Node objects) to its frequency.
    """

    def __init__(
        self, traces: dict[tuple[Node, ...], int]
    ) -> None:
        """Build a DFG from an event log.

        :param traces: The event log as a dict mapping
            each trace to its frequency.
        """
        self.__nodes: set[Node] = set()
        self.__sources: set[Node] = set()
        self.__sinks: set[Node] = set()
        self.__df_freq: dict[
            tuple[Node, Node], int
        ] = {}
        self.__sl_freq: dict[
            tuple[Node, Node], int
        ] = {}
        self.__self_loops: set[Node] = set()
        self.__short_loops: set[
            tuple[Node, Node]
        ] = set()
        self.__build(traces)
        self.__detect_self_loops()
        self.__detect_short_loops()

    def __build(
        self, traces: dict[tuple[Node, ...], int]
    ) -> None:
        """Build the DFG from an event log.

        Computes directly-follows frequencies (Definition 2)
        and short-loop frequencies (Definition 4).

        :param traces: The event log as a dict mapping
            each trace to its frequency.
        """
        for trace, count in traces.items():
            if not trace:
                continue
            self.__sources.add(trace[0])
            self.__sinks.add(trace[-1])
            for event in trace:
                self.__nodes.add(event)
            # Directly-follows frequencies
            for i in range(len(trace) - 1):
                pair: tuple[Node, Node] = (
                    trace[i], trace[i + 1]
                )
                self.__df_freq[pair] = (
                    self.__df_freq.get(pair, 0) + count
                )
            # Short-loop frequencies
            for i in range(len(trace) - 2):
                if trace[i] == trace[i + 2]:
                    pair = (trace[i], trace[i + 1])
                    self.__sl_freq[pair] = (
                        self.__sl_freq.get(pair, 0)
                        + count
                    )

    def __detect_self_loops(self) -> None:
        """Detect self-loops.

        A self-loop exists if |a -> a| > 0.
        """
        for node in self.__nodes:
            if self.df_frequency(node, node) > 0:
                self.__self_loops.add(node)

    def __detect_short_loops(self) -> None:
        """Detect short-loops per Conditions 1-2.

        A short-loop (a <-> b) exists iff:
        - Condition 1: |a -> a| = 0 and |b -> b| = 0
        - Condition 2: |a <-> b| + |b <-> a| != 0
        """
        nodes: list[Node] = sorted(
            self.__nodes,
            key=lambda n: (
                type(n).__name__, n.node_id
            ),
        )
        for i, a in enumerate(nodes):
            for b in nodes[i + 1:]:
                if (a not in self.__self_loops
                        and b not in self.__self_loops):
                    sl_ab: int = self.__sl_freq.get(
                        (a, b), 0
                    )
                    sl_ba: int = self.__sl_freq.get(
                        (b, a), 0
                    )
                    if sl_ab + sl_ba != 0:
                        self.__short_loops.add((a, b))
                        self.__short_loops.add((b, a))

    @property
    def nodes(self) -> set[Node]:
        """The set of nodes.

        :return: The nodes.
        """
        return set(self.__nodes)

    @property
    def edges(self) -> set[tuple[Node, Node]]:
        """The set of edges with positive frequency.

        Self-loop edges (a, a) are excluded per Section 3.1:
        they are removed from the DFG and restored in the
        output BPMN model at the end.

        :return: The edges (excluding self-loops).
        """
        return {
            (a, b) for (a, b), freq
            in self.__df_freq.items()
            if freq > 0 and a != b
        }

    def df_frequency(
        self, a: Node, b: Node
    ) -> int:
        """Return the directly-follows frequency |a -> b|.

        :param a: The source node.
        :param b: The target node.
        :return: The frequency.
        """
        return self.__df_freq.get((a, b), 0)

    def sl_frequency(
        self, a: Node, b: Node
    ) -> int:
        """Return the short-loop frequency |a <-> b|.

        :param a: The first node.
        :param b: The second node.
        :return: The frequency.
        """
        return self.__sl_freq.get((a, b), 0)

    @property
    def self_loops(self) -> set[Node]:
        """The set of self-loop nodes.

        :return: The self-loop nodes.
        """
        return set(self.__self_loops)

    @property
    def short_loops(self) -> set[tuple[Node, Node]]:
        """The set of short-loop pairs.

        :return: The short-loop pairs (both directions).
        """
        return set(self.__short_loops)

    @property
    def sources(self) -> set[Node]:
        """The source nodes (first node of each trace).

        :return: The source nodes.
        """
        return set(self.__sources)

    @property
    def sinks(self) -> set[Node]:
        """The sink nodes (last node of each trace).

        :return: The sink nodes.
        """
        return set(self.__sinks)

    def outgoing(
        self, node: Node
    ) -> set[tuple[Node, Node]]:
        """Return the outgoing edges of a node.

        :param node: The node.
        :return: The outgoing edges.
        """
        return {
            (a, b) for (a, b) in self.edges if a == node
        }

    def incoming(
        self, node: Node
    ) -> set[tuple[Node, Node]]:
        """Return the incoming edges of a node.

        :param node: The node.
        :return: The incoming edges.
        """
        return {
            (a, b) for (a, b) in self.edges if b == node
        }
