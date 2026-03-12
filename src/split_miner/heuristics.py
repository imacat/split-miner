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
"""SM 2.0 heuristics for improper completion and OR-splits.

Heuristic 1 (fix_improper_completion): For each AND-split
with a loop-edge (leading to a topologically earlier node),
create a preceding XOR-split and move the loop-edge to it.

Heuristic 2 (detect_or_splits): For each AND-split, check
pairwise whether successor activities are both concurrent
and mutually exclusive in different traces.  If the majority
of pairs qualify, convert the AND-split to OR-split.

Reference:
    Augusto, A., Dumas, M., & La Rosa, M. (2021).
    Automated Discovery of Process Models with True
    Concurrency and Inclusive Choices. Section 3.3.
"""
from __future__ import annotations

from collections.abc import Iterator

from split_miner.bpmn import (
    BPMNModel,
    Gateway,
    GatewayType,
    Node,
    Task,
)


def fix_improper_completion(
    model: BPMNModel,
) -> None:
    """Fix improper completion from AND-split loop-edges.

    For each AND-split with an outgoing edge that is a
    loop-edge (target is topologically before the source
    in the process graph), insert a preceding XOR-split
    and move the loop-edge to the XOR-split.

    :param model: The BPMN model to modify in place.
    """
    topo_order: dict[Node, int] = (
        _compute_topo_order(model)
    )
    # Collect AND-splits (list avoids mutation issues).
    and_splits: list[Gateway] = [
        gw for gw in model.gateways.values()
        if gw.gateway_type == GatewayType.AND
        and len(model.outgoing_edges(gw)) > 1
    ]
    for gw in and_splits:
        loop_targets: list[Node] = []
        for _, tgt in model.outgoing_edges(gw):
            gw_order: int = topo_order.get(gw, -1)
            tgt_order: int = topo_order.get(tgt, -1)
            if tgt_order <= gw_order:
                loop_targets.append(tgt)
        if not loop_targets:
            continue
        # Create XOR-split before AND-split.
        xor: Gateway = model.create_gateway(
            GatewayType.XOR
        )
        # Redirect incoming edges of AND-split to XOR.
        in_edges: set[tuple[Node, Node]] = (
            model.incoming_edges(gw)
        )
        for src, _ in in_edges:
            model.redirect_edge_target(src, gw, xor)
        # XOR -> AND (forward path)
        model.add_edge(xor, gw)
        # Move loop-edges from AND to XOR.
        for tgt in loop_targets:
            model.remove_edge(gw, tgt)
            model.add_edge(xor, tgt)


def _compute_topo_order(
    model: BPMNModel,
) -> dict[Node, int]:
    """Compute topological order via BFS from start.

    Nodes reachable from start get increasing order.
    Nodes not reachable get order -1.

    :param model: The BPMN model.
    :return: A dict mapping node to topological order.
    """
    order: dict[Node, int] = {}
    visited: set[Node] = set()
    queue: list[Node] = [model.start]
    idx: int = 0
    while queue:
        node: Node = queue.pop(0)
        if node in visited:
            continue
        visited.add(node)
        order[node] = idx
        idx += 1
        for succ in sorted(
            model.successors(node),
            key=lambda n: (
                type(n).__name__, n.node_id
            ),
        ):
            if succ not in visited:
                queue.append(succ)
    return order


def detect_or_splits(
    model: BPMNModel,
    traces: dict[
        tuple[tuple[Node, str], ...], int
    ],
) -> None:
    """Detect AND-splits that should be OR-splits.

    For each AND-split, examine successor activities
    pairwise.  A pair is "eligible for inclusiveness"
    if they are concurrent in some traces and mutually
    exclusive in others, with at least 1 exclusive
    observation per 2 concurrent observations (or
    vice-versa).

    If the majority of pairs are eligible, convert the
    AND-split (and its corresponding AND-join) to OR.

    :param model: The BPMN model to modify in place.
    :param traces: The lifecycle traces.
    """
    # Pre-compute activity presence per trace.
    trace_activities: list[
        tuple[set[Node], int]
    ] = []
    trace_overlaps: list[
        tuple[set[tuple[Node, Node]], int]
    ] = []
    for trace, count in traces.items():
        activities: set[Node] = set()
        overlaps: set[tuple[Node, Node]] = set()
        active: set[Node] = set()
        for node, lifecycle in trace:
            if lifecycle == "start":
                for other in active:
                    overlaps.add(
                        _ordered_pair(other, node)
                    )
                active.add(node)
            elif lifecycle == "end":
                active.discard(node)
                activities.add(node)
        trace_activities.append(
            (activities, count)
        )
        trace_overlaps.append(
            (overlaps, count)
        )

    and_splits: list[Gateway] = [
        gw for gw in model.gateways.values()
        if gw.gateway_type == GatewayType.AND
        and len(model.outgoing_edges(gw)) > 1
    ]

    for gw in and_splits:
        # Get successor tasks (skip gateways).
        succ_tasks: list[Task] = _get_leaf_tasks(
            model, gw
        )
        if len(succ_tasks) < 2:
            continue
        # Check pairwise.
        eligible: int = 0
        total: int = 0
        for i, a in enumerate(succ_tasks):
            for b in succ_tasks[i + 1:]:
                total += 1
                pair: tuple[Node, Node] = (
                    _ordered_pair(a, b)
                )
                conc: int = 0
                excl: int = 0
                for j, (acts, cnt) in enumerate(
                    trace_activities
                ):
                    a_in: bool = a in acts
                    b_in: bool = b in acts
                    ovlps: set[
                        tuple[Node, Node]
                    ] = trace_overlaps[j][0]
                    if a_in and b_in:
                        if pair in ovlps:
                            conc += cnt
                    elif a_in or b_in:
                        excl += cnt
                if conc > 0 and excl > 0:
                    # Footnote 4: at least 1 per 2
                    hi: int = max(conc, excl)
                    lo: int = min(conc, excl)
                    if hi <= 2 * lo:
                        eligible += 1
        if total > 0 and eligible > total / 2:
            gw.gateway_type = GatewayType.OR
            # Find and update corresponding join.
            _update_corresponding_join(model, gw)


def _ordered_pair(
    a: Node, b: Node
) -> tuple[Node, Node]:
    """Return the pair in canonical order.

    :param a: First node.
    :param b: Second node.
    :return: The ordered pair.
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


def _get_leaf_tasks(
    model: BPMNModel, gw: Gateway
) -> list[Task]:
    """Get the leaf Task successors of a gateway.

    Follows through intermediate gateways to find
    the actual Task nodes.

    :param model: The BPMN model.
    :param gw: The gateway.
    :return: The leaf tasks.
    """
    result: list[Task] = []
    queue: list[Node] = list(model.successors(gw))
    visited: set[Node] = set()
    while queue:
        node: Node = queue.pop(0)
        if node in visited:
            continue
        visited.add(node)
        if isinstance(node, Task):
            result.append(node)
        elif isinstance(node, Gateway):
            queue.extend(model.successors(node))
    return sorted(
        result,
        key=lambda t: t.node_id,
    )


def _update_corresponding_join(
    model: BPMNModel, split_gw: Gateway
) -> None:
    """Find and update the corresponding join gateway.

    Finds the AND-join that merges the paths from
    the split gateway and converts it to OR.

    :param model: The BPMN model.
    :param split_gw: The split gateway (now OR).
    """
    # BFS from split to find the convergence point.
    for node in _bfs_nodes(model, split_gw):
        if not isinstance(node, Gateway):
            continue
        if node == split_gw:
            continue
        if node.gateway_type != GatewayType.AND:
            continue
        in_edges: set[tuple[Node, Node]] = (
            model.incoming_edges(node)
        )
        if len(in_edges) > 1:
            node.gateway_type = GatewayType.OR
            return


def _bfs_nodes(
    model: BPMNModel, start: Node
) -> Iterator[Node]:
    """BFS traversal from a starting node.

    :param model: The BPMN model.
    :param start: The starting node.
    :return: Iterator of nodes in BFS order.
    """
    visited: set[Node] = set()
    queue: list[Node] = [start]
    while queue:
        node: Node = queue.pop(0)
        if node in visited:
            continue
        visited.add(node)
        yield node
        for succ in model.successors(node):
            if succ not in visited:
                queue.append(succ)
