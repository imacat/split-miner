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
"""Split Miner main pipeline.

Orchestrates the six steps of Split Miner 1.0 (Fig. 1 in the
SM 1.0 paper):
1. DFG and loops discovery
2. Concurrency discovery
3. Filtering
4. Splits discovery
5. Joins discovery
6. OR-joins minimization

Also provides Split Miner 2.0 which adds:
- Refined DFG using activity lifecycle (Definition 6)
- True concurrency via lifecycle overlap (Equation 5)
- Heuristic 1: fix improper completion from loop-edges
- Heuristic 2: detect OR-splits from mutual exclusiveness
"""
from __future__ import annotations

from split_miner.bpmn import (
    BPMNModel,
    EndEvent,
    Gateway,
    GatewayType,
    Node,
    StartEvent,
    Task,
)
from split_miner.concurrency import PrunedDFG
from split_miner.dfg import DirectlyFollowsGraph
from split_miner.filtering import FilteredDFG
from split_miner.heuristics import (
    detect_or_splits,
    fix_improper_completion,
)
from split_miner.joins import discover_joins
from split_miner.or_minimization import (
    replace_or_joins,
)
from split_miner.refined_concurrency import (
    RefinedPrunedDFG,
)
from split_miner.refined_dfg import (
    RefinedDirectlyFollowsGraph,
)
from split_miner.splits import discover_splits


def split_miner(
    traces: dict[tuple[str, ...], int],
    epsilon: float = 0.33,
    eta: float = 0.8,
) -> BPMNModel:
    """Run Split Miner 1.0 to discover a BPMN model.

    :param traces: The input event log as a dict mapping
        each trace (tuple of activity labels) to its
        frequency.
    :param epsilon: Concurrency threshold (0 to 1).
        Lower values require more balanced frequencies
        to detect concurrency.
    :param eta: Filtering percentile (0 to 1).
        Lower values retain more edges (higher fitness,
        lower precision).
    :return: The discovered BPMN process model.
    """
    # Pre-process: convert string traces to Node traces
    # (tasks only, no start/end events per Algorithm 4)
    task_map: dict[str, Task] = {}
    node_traces: dict[tuple[Node, ...], int] = {}
    for trace, count in traces.items():
        if not trace:
            continue
        node_list: list[Node] = []
        for label in trace:
            if label not in task_map:
                task_map[label] = Task(label, label)
            node_list.append(task_map[label])
        node_trace: tuple[Node, ...] = tuple(
            node_list
        )
        node_traces[node_trace] = (
            node_traces.get(node_trace, 0) + count
        )

    # Step 1: DFG and loops discovery
    dfg: DirectlyFollowsGraph = DirectlyFollowsGraph(
        node_traces
    )

    # Step 2: Concurrency discovery -> Pruned DFG
    pdfg: PrunedDFG = PrunedDFG(dfg, epsilon)

    # Step 3: Filtering
    fdfg: FilteredDFG = FilteredDFG(pdfg, eta)

    # Step 4-6: Convert to BPMN and discover gateways
    # (Algorithm 4: add start/end events after filtering)
    start: StartEvent = StartEvent("start")
    end: EndEvent = EndEvent("end")
    model: BPMNModel = _build_initial_model(
        fdfg, start, end
    )

    # Step 4: Splits discovery
    discover_splits(model, fdfg.is_concurrent)

    # Step 5: Joins discovery
    discover_joins(model)

    # Step 6: OR-joins minimization
    replace_or_joins(model)

    # Restore self-loops (Section 3.1)
    _restore_self_loops(model, dfg.self_loops)

    return model


def split_miner_2(
    traces: dict[
        tuple[tuple[str, str], ...], int
    ],
    epsilon: float = 0.33,
    eta: float = 0.8,
) -> BPMNModel:
    """Run Split Miner 2.0 to discover a BPMN model.

    Uses lifecycle-aware traces (start/end events) for
    refined DFG construction and true concurrency
    discovery, plus heuristics for improper completion
    and OR-split detection.

    :param traces: The input event log as a dict mapping
        each trace (tuple of (activity_label, lifecycle)
        pairs where lifecycle is "start" or "end") to
        its frequency.
    :param epsilon: Concurrency threshold (0 to 1).
        Minimum overlap ratio to consider two activities
        concurrent (Equation 5).
    :param eta: Filtering percentile (0 to 1).
        Lower values retain more edges.
    :return: The discovered BPMN process model.
    """
    # Pre-process: convert string traces to Node traces
    task_map: dict[str, Task] = {}
    node_traces: dict[
        tuple[tuple[Node, str], ...], int
    ] = {}
    for trace, count in traces.items():
        if not trace:
            continue
        node_list: list[tuple[Node, str]] = []
        for label, lifecycle in trace:
            if label not in task_map:
                task_map[label] = Task(
                    label, label
                )
            node_list.append(
                (task_map[label], lifecycle)
            )
        node_trace: tuple[
            tuple[Node, str], ...
        ] = tuple(node_list)
        node_traces[node_trace] = (
            node_traces.get(node_trace, 0) + count
        )

    # Step 1: Refined DFG (Definition 6)
    dfg: RefinedDirectlyFollowsGraph = (
        RefinedDirectlyFollowsGraph(node_traces)
    )

    # Step 2: Refined concurrency (Equation 5)
    pdfg: RefinedPrunedDFG = RefinedPrunedDFG(
        dfg, node_traces, epsilon
    )

    # Step 3: Filtering (shared with SM 1.0)
    fdfg: FilteredDFG = FilteredDFG(
        pdfg, eta  # type: ignore[arg-type]
    )

    # Step 4-6: Convert to BPMN and discover gateways
    start: StartEvent = StartEvent("start")
    end: EndEvent = EndEvent("end")
    model: BPMNModel = _build_initial_model(
        fdfg, start, end
    )

    # Step 4: Splits discovery
    discover_splits(model, fdfg.is_concurrent)

    # Step 5: Joins discovery
    discover_joins(model)

    # Step 6: OR-joins minimization
    replace_or_joins(model)

    # Heuristic 1: Fix improper completion
    fix_improper_completion(model)

    # Heuristic 2: Detect OR-splits
    detect_or_splits(model, node_traces)

    # Restore self-loops (last step, same as SM 1.0)
    _restore_self_loops(model, dfg.self_loops)

    return model


def _build_initial_model(
    fdfg: FilteredDFG,
    start: StartEvent,
    end: EndEvent,
) -> BPMNModel:
    """Build the initial BPMN model from a filtered DFG.

    Implements Algorithm 4 (lines 1-8): create start/end
    events, add tasks and filtered edges, then connect
    start to sources and sinks to end.

    :param fdfg: The filtered DFG.
    :param start: The start event.
    :param end: The end event.
    :return: The initial BPMN model.
    """
    model: BPMNModel = BPMNModel(start, end)

    # Add tasks
    for node in fdfg.nodes:
        if isinstance(node, Task):
            model.add_task(node)

    # Add all filtered edges
    for src, tgt in fdfg.edges:
        model.add_edge(src, tgt)

    # Connect start event to source tasks and
    # sink tasks to end event (Algorithm 4, line 6)
    for src in fdfg.sources:
        model.add_edge(start, src)
    for snk in fdfg.sinks:
        model.add_edge(snk, end)

    return model


def _restore_self_loops(
    model: BPMNModel, self_loops: set[Node]
) -> None:
    """Restore self-loops in the BPMN model.

    For each task with a self-loop, insert an XOR-join
    before the task and an XOR-split after it, with a
    back-edge from the split to the join.

    :param model: The BPMN model to modify.
    :param self_loops: The set of self-loop nodes.
    """
    for node in self_loops:
        if not isinstance(node, Task):
            continue
        if node.node_id not in model.tasks:
            continue
        task_node: Task = model.get_task(
            node.node_id
        )

        # Create XOR-join before the task
        join: Gateway = model.create_gateway(
            GatewayType.XOR
        )
        # Redirect all incoming edges of task to join
        in_edges: set[tuple[Node, Node]] = (
            model.incoming_edges(task_node)
        )
        for src, _ in in_edges:
            model.redirect_edge_target(
                src, task_node, join
            )
        model.add_edge(join, task_node)

        # Create XOR-split after the task
        split: Gateway = model.create_gateway(
            GatewayType.XOR
        )
        # Redirect all outgoing edges of task to split
        out_edges: set[tuple[Node, Node]] = (
            model.outgoing_edges(task_node)
        )
        for _, tgt in out_edges:
            model.remove_edge(task_node, tgt)
            model.add_edge(split, tgt)
        model.add_edge(task_node, split)

        # Back-edge for the self-loop
        model.add_edge(split, join)
