from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from . import nodes
from .state import ReelState

ORDER = ["analyze_media", "fetch_trends", "plan_content", "suggest_music",
         "make_voiceover", "render_reel", "save_package"]


def build_graph():
    g = StateGraph(ReelState)
    for name in ORDER:
        g.add_node(name, getattr(nodes, name))
    g.add_edge(START, ORDER[0])
    for a, b in zip(ORDER, ORDER[1:]):
        g.add_edge(a, b)
    g.add_edge(ORDER[-1], END)
    return g.compile()
