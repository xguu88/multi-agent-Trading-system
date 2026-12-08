"""Public recommendation entry points, loaded only when requested."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .graph import build_recommendation_graph
    from .supervisor import SupervisorOrchestrator

__all__ = ["SupervisorOrchestrator", "build_recommendation_graph"]


def __getattr__(name: str):
    if name == "SupervisorOrchestrator":
        from .supervisor import SupervisorOrchestrator

        return SupervisorOrchestrator
    if name == "build_recommendation_graph":
        from .graph import build_recommendation_graph

        return build_recommendation_graph
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
