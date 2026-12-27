"""Build the Route-A graph: retrieval evaluation + controlled answer/refusal.

There are no refinement or web-search nodes in this graph.  The retrieval
evaluation label is not an answer-confidence score: only ``correct`` enters
official-evidence generation, while ``ambiguous``/``incorrect`` take the
deterministic refusal node without any paid correction call.
"""
from __future__ import annotations

from langgraph.graph import END, StateGraph

from .nodes import CRAGNodes
from .state import AgentState

def build_crag_graph(nodes: CRAGNodes | None = None) -> object:
    """Build and compile the retrieval-evaluation/answer graph.

    Args:
        nodes: Optional node collection (tests inject a preconfigured instance).

    Returns:
        object: Compiled graph application.
    """
    graph_nodes = nodes or CRAGNodes()
    workflow = StateGraph(AgentState)

    workflow.add_node("retrieve", graph_nodes.retrieve)
    workflow.add_node("evaluate", graph_nodes.evaluate)
    workflow.add_node("generate", graph_nodes.generate)
    workflow.add_node("refuse", graph_nodes.refuse)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "evaluate")

    def route_after_evaluate(state: AgentState) -> str:
        """Allow generation only for the ``correct`` retrieval label.

        Args:
            state: Current state.

        Returns:
            str: Route key.
        """
        return "generate" if state.get("confidence") == "correct" else "refuse"

    workflow.add_conditional_edges(
        "evaluate",
        route_after_evaluate,
        {"generate": "generate", "refuse": "refuse"},
    )
    workflow.add_edge("generate", END)
    workflow.add_edge("refuse", END)

    return workflow.compile()
