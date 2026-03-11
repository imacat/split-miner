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
"""BPMN process model data structures.

Defines the BPMN model representation (Definition 6 in the SM 1.0
paper): start/end events, tasks, gateways (AND/XOR/OR), and
sequence flows.
"""
from __future__ import annotations

from enum import Enum, auto


class GatewayType(Enum):
    """The type of a BPMN gateway."""

    AND = auto()
    """Parallel gateway."""
    XOR = auto()
    """Exclusive gateway."""
    OR = auto()
    """Inclusive gateway."""


class Node:
    """A node in a BPMN process model.

    Equality and hashing consider both the node type and ID,
    so that ``Task("x")`` and ``Gateway("x")`` are distinct.

    :param node_id: The unique identifier.
    :param label: The display label.
    """

    def __init__(
        self, node_id: str, label: str | None = None
    ) -> None:
        """Initialize a node.

        :param node_id: The unique identifier.
        :param label: The display label.
        """
        self.__node_id: str = node_id
        self.__label: str | None = label

    @property
    def node_id(self) -> str:
        """The unique identifier.

        :return: The node ID.
        """
        return self.__node_id

    @property
    def label(self) -> str | None:
        """The display label.

        :return: The label, or None.
        """
        return self.__label

    def __eq__(self, other: object) -> bool:
        """Check equality by type and node ID.

        :param other: The other object.
        :return: True if equal.
        """
        if not isinstance(other, Node):
            return NotImplemented
        return (type(self) is type(other)
                and self.__node_id == other.__node_id)

    def __hash__(self) -> int:
        """Return the hash.

        :return: The hash value.
        """
        return hash((type(self), self.__node_id))

    def __repr__(self) -> str:
        """Return a string representation.

        :return: The string representation.
        """
        if self.__label:
            return (
                f"{type(self).__name__}"
                f"({self.__node_id!r},"
                f" label={self.__label!r})"
            )
        return f"{type(self).__name__}({self.__node_id!r})"


class StartEvent(Node):
    """A BPMN start event."""

    pass


class EndEvent(Node):
    """A BPMN end event."""

    pass


class Task(Node):
    """A BPMN task (activity).

    :param node_id: The unique identifier.
    :param label: The activity label.
    """

    def __init__(self, node_id: str, label: str) -> None:
        """Initialize a task.

        :param node_id: The unique identifier.
        :param label: The activity label.
        """
        super().__init__(node_id, label)


class Gateway(Node):
    """A BPMN gateway.

    :param node_id: The unique identifier.
    :param gateway_type: The gateway type (AND/XOR/OR).
    """

    def __init__(
        self, node_id: str, gateway_type: GatewayType
    ) -> None:
        """Initialize a gateway.

        :param node_id: The unique identifier.
        :param gateway_type: The gateway type.
        """
        super().__init__(node_id)
        self.__gateway_type: GatewayType = gateway_type

    @property
    def gateway_type(self) -> GatewayType:
        """The gateway type.

        :return: The gateway type.
        """
        return self.__gateway_type

    @gateway_type.setter
    def gateway_type(self, value: GatewayType) -> None:
        """Set the gateway type.

        :param value: The new gateway type.
        """
        self.__gateway_type = value

    def __repr__(self) -> str:
        """Return a string representation.

        :return: The string representation.
        """
        return (
            f"Gateway({self.node_id!r},"
            f" {self.__gateway_type.name})"
        )


class BPMNModel:
    """A BPMN process model (Definition 6).

    M = (i, o, T, G, Em) where i is the start event, o is
    the end event, T is the set of tasks, G is the set of
    gateways, and Em is the set of edges.

    Edges are stored as ``tuple[Node, Node]`` pairs, so
    different node types with the same ID never collide.

    :param start: The start event.
    :param end: The end event.
    """

    def __init__(
        self, start: StartEvent, end: EndEvent
    ) -> None:
        """Initialize a BPMN model.

        :param start: The start event.
        :param end: The end event.
        """
        self.__start: StartEvent = start
        self.__end: EndEvent = end
        self.__tasks: dict[str, Task] = {}
        self.__gateways: dict[str, Gateway] = {}
        self.__edges: set[tuple[Node, Node]] = set()
        self.__gateway_counter: int = 0

    @property
    def start(self) -> StartEvent:
        """The start event.

        :return: The start event.
        """
        return self.__start

    @property
    def end(self) -> EndEvent:
        """The end event.

        :return: The end event.
        """
        return self.__end

    @property
    def tasks(self) -> dict[str, Task]:
        """The tasks, keyed by node ID.

        :return: The tasks.
        """
        return dict(self.__tasks)

    @property
    def gateways(self) -> dict[str, Gateway]:
        """The gateways, keyed by node ID.

        :return: The gateways.
        """
        return dict(self.__gateways)

    @property
    def edges(self) -> set[tuple[Node, Node]]:
        """The set of edges (source node, target node).

        :return: The edges.
        """
        return set(self.__edges)

    def add_task(self, task: Task) -> None:
        """Add a task.

        :param task: The task to add.
        """
        self.__tasks[task.node_id] = task

    def add_gateway(self, gateway: Gateway) -> None:
        """Add a gateway.

        :param gateway: The gateway to add.
        """
        self.__gateways[gateway.node_id] = gateway

    def create_gateway(
        self, gateway_type: GatewayType
    ) -> Gateway:
        """Create and add a new gateway with a unique ID.

        :param gateway_type: The gateway type.
        :return: The new gateway.
        """
        self.__gateway_counter += 1
        gw: Gateway = Gateway(
            f"gw_{self.__gateway_counter}", gateway_type
        )
        self.add_gateway(gw)
        return gw

    def add_edge(
        self, source: Node, target: Node
    ) -> None:
        """Add an edge.

        :param source: The source node.
        :param target: The target node.
        """
        self.__edges.add((source, target))

    def remove_edge(
        self, source: Node, target: Node
    ) -> None:
        """Remove an edge.

        :param source: The source node.
        :param target: The target node.
        """
        self.__edges.discard((source, target))

    def outgoing_edges(
        self, node: Node
    ) -> set[tuple[Node, Node]]:
        """Return outgoing edges of a node.

        :param node: The node.
        :return: The outgoing edges.
        """
        return {
            (s, t) for s, t in self.__edges if s == node
        }

    def incoming_edges(
        self, node: Node
    ) -> set[tuple[Node, Node]]:
        """Return incoming edges of a node.

        :param node: The node.
        :return: The incoming edges.
        """
        return {
            (s, t) for s, t in self.__edges if t == node
        }

    def successors(self, node: Node) -> set[Node]:
        """Return the successor nodes.

        :param node: The node.
        :return: The successor nodes.
        """
        return {t for _, t in self.outgoing_edges(node)}

    def predecessors(self, node: Node) -> set[Node]:
        """Return the predecessor nodes.

        :param node: The node.
        :return: The predecessor nodes.
        """
        return {s for s, _ in self.incoming_edges(node)}

    @property
    def all_nodes(self) -> set[Node]:
        """All nodes in the model.

        :return: The set of all nodes.
        """
        nodes: set[Node] = {self.__start, self.__end}
        nodes.update(self.__tasks.values())
        nodes.update(self.__gateways.values())
        return nodes

    def get_task(self, label: str) -> Task:
        """Return the task with the given label.

        :param label: The task label (node ID).
        :return: The task.
        :raises KeyError: If the task is not found.
        """
        return self.__tasks[label]

    def redirect_edge_target(
        self,
        source: Node,
        old_target: Node,
        new_target: Node,
    ) -> None:
        """Redirect an edge to a new target.

        :param source: The source node.
        :param old_target: The old target node.
        :param new_target: The new target node.
        """
        self.remove_edge(source, old_target)
        self.add_edge(source, new_target)
