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
"""Join gateway discovery using RPST.

Implements Section 3.6 of the SM 1.0 paper: Algorithm 8 for
discovering join gateways based on the Refined Process Structure
Tree (RPST), computed via SPQR-tree decomposition.

Uses node-splitting normalization from Polyvyanyy et al.
(2011), Section 4 to handle non-biconnected graphs.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from spqrtree import MultiGraph, NodeType, SPQRTree

from split_miner.bpmn import (
    BPMNModel,
    Gateway,
    GatewayType,
    Node,
    Task,
)


class _SplitProxy:
    """Proxy vertex for node-splitting normalization.

    Represents one half of a split node: either the
    incoming side (*x) or the outgoing side (x*), per
    Polyvyanyy et al. (2011), Definition 2.

    :param original: The original node being split.
    :param side: "in" for incoming, "out" for outgoing.
    """

    def __init__(
        self, original: Node, side: str
    ) -> None:
        """Initialize a split proxy.

        :param original: The original node.
        :param side: "in" or "out".
        """
        self.original: Node = original
        self.side: str = side

    def __repr__(self) -> str:
        """Return a string representation.

        :return: The string representation.
        """
        return (
            f"_SplitProxy({self.original!r}, "
            f"{self.side!r})"
        )

    def __eq__(self, other: object) -> bool:
        """Check equality.

        :return: True if equal.
        """
        if not isinstance(other, _SplitProxy):
            return NotImplemented
        return (
            self.original == other.original
            and self.side == other.side
        )

    def __hash__(self) -> int:
        """Return the hash.

        :return: The hash value.
        """
        return hash(
            (hash(self.original), self.side)
        )


@dataclass
class SESEFragment:
    """A single-entry single-exit fragment.

    :param entry: The entry node.
    :param exit_node: The exit node.
    :param edges: The directed edges in this fragment.
    :param fragment_type: The SPQR-tree node type.
    :param children: The child fragments.
    """

    entry: Node
    exit_node: Node
    edges: set[tuple[Node, Node]]
    fragment_type: NodeType
    children: list[SESEFragment] = field(
        default_factory=list
    )

    @property
    def nodes(self) -> set[Node]:
        """The set of nodes in this fragment.

        :return: The nodes.
        """
        result: set[Node] = set()
        for src, tgt in self.edges:
            result.add(src)
            result.add(tgt)
        return result


def discover_joins(model: BPMNModel) -> None:
    """Discover join gateways (Algorithm 8).

    Uses the RPST (via SPQR-tree) to determine join types:
    - Loop-join -> XOR
    - Homogeneous SESE -> match the SESE type
    - Heterogeneous SESE -> OR

    :param model: The BPMN model to modify in place.
    """
    fragments: list[SESEFragment] = build_rpst(model)
    # Track join gateways created during processing
    created_joins: set[Node] = set()

    # Process fragments bottom-up
    for fragment in fragments:
        # Include created joins in the scope
        frag_nodes: set[Node] = (
            fragment.nodes | created_joins
        )

        for node in frag_nodes:
            # Only process tasks (Algorithm 8, line 8)
            if not isinstance(node, Task):
                continue
            # Check model's current incoming edges
            # within the fragment scope
            all_in: set[tuple[Node, Node]] = (
                model.incoming_edges(node)
            )
            in_edges: set[tuple[Node, Node]] = {
                (s, t) for s, t in all_in
                if s in frag_nodes
            }
            if len(in_edges) <= 1:
                continue

            # Create a join gateway
            gw: Gateway = model.create_gateway(
                GatewayType.OR
            )
            created_joins.add(gw)
            model.add_edge(gw, node)

            # Redirect incoming edges to the gateway
            for src, _ in in_edges:
                model.redirect_edge_target(
                    src, node, gw
                )

            # Determine gateway type
            if _is_loop_join(model, gw):
                gw.gateway_type = GatewayType.XOR
            else:
                is_homo, gw_type = _classify_fragment(
                    model, fragment
                )
                if is_homo:
                    gw.gateway_type = gw_type
                else:
                    gw.gateway_type = GatewayType.OR


def _normalize_edges(
    all_nodes: set[Node],
    directed_edges: set[tuple[Node, Node]],
) -> tuple[
    set[tuple[Node | _SplitProxy,
              Node | _SplitProxy]],
    dict[_SplitProxy, Node],
    dict[Node, _SplitProxy],
    dict[Node, _SplitProxy],
]:
    """Apply node-splitting normalization.

    Splits each node that has more than one incoming AND
    more than one outgoing edge into two proxy nodes
    (*x for incoming, x* for outgoing), connected by a
    fresh edge.  This makes C(G) biconnected per
    Polyvyanyy et al. (2011), Lemma 5.

    :param all_nodes: All nodes in the graph.
    :param directed_edges: The directed edges.
    :return: (normalized_edges, proxy_map,
        proxy_in_map, proxy_out_map).
    """
    in_deg: dict[Node, int] = {}
    out_deg: dict[Node, int] = {}
    for node in all_nodes:
        in_deg[node] = 0
        out_deg[node] = 0
    for src, tgt in directed_edges:
        out_deg[src] = out_deg.get(src, 0) + 1
        in_deg[tgt] = in_deg.get(tgt, 0) + 1

    to_split: set[Node] = {
        n for n in all_nodes
        if in_deg.get(n, 0) > 1
        and out_deg.get(n, 0) > 1
    }

    empty_proxy: dict[_SplitProxy, Node] = {}
    empty_in: dict[Node, _SplitProxy] = {}
    empty_out: dict[Node, _SplitProxy] = {}
    if not to_split:
        return (
            directed_edges, empty_proxy,
            empty_in, empty_out,
        )

    proxy_in: dict[Node, _SplitProxy] = {
        n: _SplitProxy(n, "in")
        for n in to_split
    }
    proxy_out: dict[Node, _SplitProxy] = {
        n: _SplitProxy(n, "out")
        for n in to_split
    }
    proxy_map: dict[_SplitProxy, Node] = {}
    for n in to_split:
        proxy_map[proxy_in[n]] = n
        proxy_map[proxy_out[n]] = n

    norm_edges: set[
        tuple[
            Node | _SplitProxy,
            Node | _SplitProxy,
        ]
    ] = set()
    for src, tgt in directed_edges:
        new_src: Node | _SplitProxy = (
            proxy_out.get(src, src)
        )
        new_tgt: Node | _SplitProxy = (
            proxy_in.get(tgt, tgt)
        )
        norm_edges.add((new_src, new_tgt))

    for n in to_split:
        norm_edges.add((proxy_in[n], proxy_out[n]))

    return norm_edges, proxy_map, proxy_in, proxy_out


def build_rpst(
    model: BPMNModel,
) -> list[SESEFragment]:
    """Build the RPST of a BPMN model via SPQR-tree.

    Applies node-splitting normalization (Polyvyanyy et
    al., 2011, Section 4) before SPQR-tree computation:
    nodes with >1 incoming AND >1 outgoing edges are split
    into two proxy nodes, making C(G) biconnected.  After
    computing the SPQR-tree, fragments are projected back
    onto the original graph by mapping proxy nodes to their
    originals and removing fresh (splitting) edges.

    Falls back to a single R-type fragment if the graph is
    too small or if construction fails despite
    normalization.

    :param model: The BPMN model.
    :return: SESE fragments ordered bottom-up.
    """
    start: Node = model.start
    end: Node = model.end
    directed_edges: set[tuple[Node, Node]] = model.edges

    # Node-splitting normalization (Section 4)
    norm_edges: set[
        tuple[
            Node | _SplitProxy,
            Node | _SplitProxy,
        ]
    ]
    proxy_map: dict[_SplitProxy, Node]
    proxy_in: dict[Node, _SplitProxy]
    proxy_out: dict[Node, _SplitProxy]
    norm_edges, proxy_map, proxy_in, proxy_out = (
        _normalize_edges(
            model.all_nodes, directed_edges
        )
    )

    # Build undirected multigraph
    mg: MultiGraph = MultiGraph()
    for src, tgt in norm_edges:
        mg.add_vertex(src)
        mg.add_vertex(tgt)

    for src, tgt in norm_edges:
        mg.add_edge(src, tgt)

    # Add back-edge: end -> start (undirected).
    # StartEvent has no incoming edges and EndEvent
    # has no outgoing edges, so they are never split.
    mg.add_edge(end, start)

    # Build lookup: normalized undirected endpoint
    # pair -> original directed edge.
    ep_to_dir: dict[
        frozenset, tuple[Node, Node]
    ] = {}
    for src, tgt in directed_edges:
        nsrc: Node | _SplitProxy = (
            proxy_out.get(src, src)
        )
        ntgt: Node | _SplitProxy = (
            proxy_in.get(tgt, tgt)
        )
        key: frozenset = frozenset({nsrc, ntgt})
        ep_to_dir[key] = (src, tgt)

    back_ep: frozenset = frozenset({start, end})

    # Build SPQR-tree
    if mg.num_edges() < 2 or mg.num_vertices() < 3:
        return _fallback_single_fragment(model)

    try:
        tree: SPQRTree = SPQRTree(mg)
    except (ValueError, IndexError):
        return _fallback_single_fragment(model)

    # Extract SESE fragments from SPQR-tree nodes
    fragments: list[SESEFragment] = []
    _extract_fragments(
        tree.root, directed_edges, back_ep,
        ep_to_dir, fragments, proxy_map
    )

    # Remove fragments emptied by fresh edge removal
    fragments = [f for f in fragments if f.edges]

    # Sort bottom-up (smallest first)
    fragments.sort(key=lambda f: len(f.edges))
    return fragments


def _extract_fragments(
    spqr_node,
    directed_edges: set[tuple[Node, Node]],
    back_ep: frozenset,
    ep_to_dir: dict[
        frozenset, tuple[Node, Node]
    ],
    fragments: list[SESEFragment],
    proxy_map: dict[_SplitProxy, Node]
    | None = None,
) -> None:
    """Recursively extract SESE fragments from SPQR-tree.

    When node-splitting normalization is used, proxy_map
    maps split proxy vertices back to original nodes.
    Fresh edges (from splitting) are automatically
    excluded because they have no entry in ep_to_dir.

    :param spqr_node: The SPQR-tree node.
    :param directed_edges: The original directed edges.
    :param back_ep: The back-edge endpoint pair.
    :param ep_to_dir: Map from endpoint pair to directed
        edge.
    :param fragments: The output list of fragments.
    :param proxy_map: Map from split proxy to original
        node, or None if no normalization was applied.
    """
    if proxy_map is None:
        proxy_map = {}

    # Process children first (bottom-up)
    for child in spqr_node.children:
        _extract_fragments(
            child, directed_edges, back_ep,
            ep_to_dir, fragments, proxy_map
        )

    # Skip Q-nodes (trivial, single edge)
    if spqr_node.type == NodeType.Q:
        return

    # Collect real (non-virtual) directed edges in this
    # skeleton
    frag_edges: set[tuple[Node, Node]] = set()

    for edge in spqr_node.skeleton.edges:
        if edge.virtual:
            continue
        key: frozenset = frozenset(
            {edge.u, edge.v}
        )
        if key == back_ep:
            continue
        directed: tuple[Node, Node] | None = (
            ep_to_dir.get(key)
        )
        if directed is not None:
            frag_edges.add(directed)

    # Also collect edges from child subtrees
    for child in spqr_node.children:
        _collect_subtree_edges(
            child, back_ep, ep_to_dir,
            frag_edges
        )

    if not frag_edges:
        return

    # Map poles back to original nodes (for
    # node-splitting normalization)
    poles: tuple = spqr_node.poles
    u_pole: Node = proxy_map.get(
        poles[0], poles[0]
    )
    v_pole: Node = proxy_map.get(
        poles[1], poles[1]
    )

    entry: Node
    exit_node: Node
    entry, exit_node = _determine_entry_exit(
        (u_pole, v_pole), frag_edges,
        directed_edges
    )

    fragment: SESEFragment = SESEFragment(
        entry=entry,
        exit_node=exit_node,
        edges=frag_edges,
        fragment_type=spqr_node.type,
    )
    fragments.append(fragment)


def _collect_subtree_edges(
    spqr_node,
    back_ep: frozenset,
    ep_to_dir: dict[
        frozenset, tuple[Node, Node]
    ],
    result: set[tuple[Node, Node]],
) -> None:
    """Collect all real directed edges in an SPQR subtree.

    :param spqr_node: The SPQR-tree node.
    :param back_ep: The back-edge endpoint pair.
    :param ep_to_dir: Map from endpoint pair to directed
        edge.
    :param result: The output set of edges.
    """
    for edge in spqr_node.skeleton.edges:
        if edge.virtual:
            continue
        key: frozenset = frozenset(
            {edge.u, edge.v}
        )
        if key == back_ep:
            continue
        directed: tuple[Node, Node] | None = (
            ep_to_dir.get(key)
        )
        if directed is not None:
            result.add(directed)
    for child in spqr_node.children:
        _collect_subtree_edges(
            child, back_ep, ep_to_dir, result
        )


def _determine_entry_exit(
    poles: tuple,
    frag_edges: set[tuple[Node, Node]],
    all_edges: set[tuple[Node, Node]],
) -> tuple[Node, Node]:
    """Determine entry and exit nodes of a SESE fragment.

    The entry node has incoming edges from outside the
    fragment; the exit node has outgoing edges to outside.

    :param poles: The two pole vertices (Node objects).
    :param frag_edges: The edges in the fragment.
    :param all_edges: All directed edges.
    :return: (entry, exit) nodes.
    """
    u: Node = poles[0]
    v: Node = poles[1]
    frag_nodes: set[Node] = set()
    for src, tgt in frag_edges:
        frag_nodes.add(src)
        frag_nodes.add(tgt)

    # Count incoming edges from outside the fragment
    # for each pole
    u_in_from_outside: int = sum(
        1 for s, t in all_edges
        if t == u and s not in frag_nodes
    )
    v_in_from_outside: int = sum(
        1 for s, t in all_edges
        if t == v and s not in frag_nodes
    )

    # Count outgoing edges from each pole into fragment
    u_out_to_frag: int = sum(
        1 for s, t in frag_edges if s == u
    )
    v_out_to_frag: int = sum(
        1 for s, t in frag_edges if s == v
    )

    # Entry is the pole with more flow into the fragment
    # Exit is the other pole
    if u_out_to_frag > v_out_to_frag:
        return u, v
    if v_out_to_frag > u_out_to_frag:
        return v, u

    # Fallback: check incoming from outside
    if u_in_from_outside >= v_in_from_outside:
        return u, v
    return v, u


def _classify_fragment(
    model: BPMNModel, fragment: SESEFragment
) -> tuple[bool, GatewayType]:
    """Classify a SESE fragment as homogeneous or not.

    A fragment is homogeneous if all split gateways it
    contains are of the same type.

    :param model: The BPMN model.
    :param fragment: The fragment.
    :return: (is_homogeneous, gateway_type).
    """
    gateway_types: set[GatewayType] = set()
    for node in fragment.nodes:
        if isinstance(node, Gateway):
            # Only consider split gateways
            if len(model.outgoing_edges(node)) > 1:
                gateway_types.add(node.gateway_type)

    if len(gateway_types) == 1:
        return True, next(iter(gateway_types))
    if len(gateway_types) == 0:
        return True, GatewayType.XOR
    return False, GatewayType.OR


def _is_loop_join(
    model: BPMNModel, join: Node
) -> bool:
    """Check if a join is a loop-join (Definition 12).

    A join is a loop-join if there exists a predecessor p
    of the join such that there is a directed path from
    the join back to p (forming a cycle).

    :param model: The BPMN model.
    :param join: The join gateway node.
    :return: True if it is a loop-join.
    """
    preds: set[Node] = model.predecessors(join)
    if not preds:
        return False

    # BFS forward from join's successor to see if we
    # can reach any predecessor
    succs: set[Node] = model.successors(join)
    visited: set[Node] = set()
    queue: deque[Node] = deque(succs)

    while queue:
        node: Node = queue.popleft()
        if node in visited:
            continue
        visited.add(node)
        if node in preds:
            return True
        for _, succ in model.outgoing_edges(node):
            if succ not in visited:
                queue.append(succ)
    return False


def _fallback_single_fragment(
    model: BPMNModel,
) -> list[SESEFragment]:
    """Create a single fragment covering the whole model.

    Used when the graph is too small for SPQR-tree
    decomposition, or when construction fails despite
    node-splitting normalization.

    :param model: The BPMN model.
    :return: A single SESE fragment.
    """
    fragment: SESEFragment = SESEFragment(
        entry=model.start,
        exit_node=model.end,
        edges=model.edges,
        fragment_type=NodeType.R,
    )
    return [fragment]
