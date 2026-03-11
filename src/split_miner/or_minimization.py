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
"""OR-joins minimization.

Implements Section 3.7 of the SM 1.0 paper: Algorithm 9 for
checking OR-join semantics and replacing trivial OR-joins with
AND or XOR joins using the minimal dominator concept
(Definition 13).
"""
from __future__ import annotations

from collections import deque

import networkx as nx

from split_miner.bpmn import (
    BPMNModel,
    Gateway,
    GatewayType,
    Node,
)


def replace_or_joins(model: BPMNModel) -> None:
    """Replace trivial OR-joins with AND or XOR joins.

    For each OR-join gateway, check its semantic using
    Algorithm 9 and replace if trivial.

    :param model: The BPMN model to modify in place.
    """
    or_joins: list[Gateway] = [
        gw for gw in model.gateways.values()
        if (gw.gateway_type == GatewayType.OR
            and len(model.incoming_edges(gw)) > 1)
    ]

    for jo in or_joins:
        semantic: GatewayType | None = (
            _check_or_join_semantic(model, jo)
        )
        if semantic is not None:
            jo.gateway_type = semantic


def _check_or_join_semantic(
    model: BPMNModel, jo: Gateway
) -> GatewayType | None:
    """Check the semantic of an OR-join (Algorithm 9).

    :param model: The BPMN model.
    :param jo: The OR-join gateway.
    :return: XOR or AND if trivial, None if non-trivial.
    """
    # Find minimal dominator
    d: Node | None = _find_minimal_dominator(
        model, jo
    )
    if d is None:
        return None

    # Collect split gateways on paths from d to jo
    g_s: set[Gateway] = _split_gateways_on_paths(
        model, d, jo
    )
    if not g_s:
        return GatewayType.XOR

    # Collect outgoing edges of split gateways
    e_s: set[tuple[Node, Node]] = set()
    for gs in g_s:
        e_s.update(model.outgoing_edges(gs))

    # Build T[e] -> incoming edges of jo reachable from e
    jo_in_edges: set[tuple[Node, Node]] = (
        model.incoming_edges(jo)
    )
    t_map: dict[
        tuple[Node, Node], set[tuple[Node, Node]]
    ] = {}

    for e in e_s:
        _, x = e
        reachable: set[Node] = _reachable_nodes(
            model, x, jo
        )
        t_map[e] = {
            (s, t) for s, t in jo_in_edges
            if s in reachable
        }

    # Check for XOR escape (empty T[e] from XOR source)
    semantic: GatewayType | None = None
    for e in e_s:
        if (not t_map[e]
                and isinstance(e[0], Gateway)
                and e[0].gateway_type
                == GatewayType.XOR):
            semantic = GatewayType.XOR

    # Check split relations
    for gs in g_s:
        gs_out: list[tuple[Node, Node]] = list(
            model.outgoing_edges(gs)
        )
        for i, e1 in enumerate(gs_out):
            for e2 in gs_out[i + 1:]:
                intersection: set[tuple[Node, Node]] = (
                    t_map[e1] & t_map[e2]
                )
                s1: set[tuple[Node, Node]] = (
                    t_map[e1] - intersection
                )
                s2: set[tuple[Node, Node]] = (
                    t_map[e2] - intersection
                )
                if s1 and s2:
                    gs_semantic: GatewayType = (
                        gs.gateway_type
                    )
                    if (semantic is not None
                            and semantic
                            != gs_semantic):
                        return None  # Non-trivial OR
                    semantic = gs_semantic

    return semantic


def _find_minimal_dominator(
    model: BPMNModel, jo: Node
) -> Node | None:
    """Find the minimal dominator of an OR-join.

    The minimal dominator is the closest split gateway
    that dominates the OR-join (Definition 13).

    :param model: The BPMN model.
    :param jo: The OR-join gateway.
    :return: The minimal dominator, or None.
    """
    g: nx.DiGraph = nx.DiGraph()
    for src, tgt in model.edges:
        g.add_edge(src, tgt)

    start: Node = model.start
    if start not in g or jo not in g:
        return None

    dom: dict[Node, Node] = nx.immediate_dominators(
        g, start
    )

    # Walk up the dominator tree from jo to find the
    # nearest split gateway dominator
    current: Node = jo
    visited: set[Node] = set()
    while current in dom and current not in visited:
        visited.add(current)
        d: Node = dom[current]
        if d == current:
            break
        if (isinstance(d, Gateway)
                and len(model.outgoing_edges(d)) > 1):
            return d
        current = d
    return None


def _split_gateways_on_paths(
    model: BPMNModel, d: Node, jo: Node
) -> set[Gateway]:
    """Find split gateways on paths from d to jo.

    :param model: The BPMN model.
    :param d: The dominator.
    :param jo: The OR-join.
    :return: The set of split gateway nodes.
    """
    # BFS from d, stopping at jo
    reachable: set[Node] = _reachable_nodes(
        model, d, jo
    )
    reachable.add(d)

    result: set[Gateway] = set()
    for node in reachable:
        if (isinstance(node, Gateway)
                and len(model.outgoing_edges(node))
                > 1):
            result.add(node)
    return result


def _reachable_nodes(
    model: BPMNModel,
    start: Node,
    stop: Node,
) -> set[Node]:
    """Find all nodes reachable from start, stopping
    at stop.

    :param model: The BPMN model.
    :param start: The start node.
    :param stop: The stop node (not crossed).
    :return: The set of reachable nodes.
    """
    visited: set[Node] = set()
    queue: deque[Node] = deque([start])
    while queue:
        node: Node = queue.popleft()
        if node in visited:
            continue
        visited.add(node)
        if node == stop:
            continue
        for _, succ in model.outgoing_edges(node):
            if succ not in visited:
                queue.append(succ)
    return visited
