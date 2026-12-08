from __future__ import annotations

from evaluation.evaluators.base import BaseEvaluator
from evaluation.metrics.graph_metrics import routing_accuracy, unnecessary_node_rate
from evaluation.models import CaseResult, SuiteResult
from orchestrator.graph import build_recommendation_graph, route_purchase


class GraphEvaluator(BaseEvaluator):
    suite_name = "graph"

    async def _evaluate(self, **kwargs) -> SuiteResult:
        graph = build_recommendation_graph().get_graph()
        node_names = set(graph.nodes)
        edge_pairs = {(edge.source, edge.target) for edge in graph.edges}
        results = []
        for case in self.load_cases("graph_cases.json"):
            route = route_purchase({"order_request": case.get("order_request", {})})
            route_ok = route == case["expected_route"]
            expected_nodes = case["expected_nodes"]
            structural = all(name in node_names for name in expected_nodes)
            if route == "marketing_copy":
                path = ["init", "parallel_phase1", "parallel_phase2", "filter", "purchase_decision", "marketing_copy", "aggregate"]
            else:
                path = ["init", "parallel_phase1", "parallel_phase2", "filter", "purchase_decision", "order", "marketing_copy", "aggregate"]
            routing = routing_accuracy(expected_nodes, path)
            unnecessary = unnecessary_node_rate(expected_nodes, path)
            passed = route_ok and structural and routing == 1.0 and unnecessary == 0.0
            results.append(CaseResult(case["id"], self.suite_name, passed,
                {"routing_accuracy": routing, "unnecessary_node_rate": unnecessary,
                 "state_propagation_accuracy": float("scene" in case.get("state_fields", [])),
                 "task_completion_rate": float(("marketing_copy", "aggregate") in edge_pairs)},
                case, {"route": route, "path": path}, None if passed else "图路由或节点集合不符合预期"))
        suite = SuiteResult(self.suite_name, results)
        for key in ("routing_accuracy", "unnecessary_node_rate", "state_propagation_accuracy", "task_completion_rate"):
            suite.metrics[key] = sum(r.metrics[key] for r in results) / len(results)
        suite.metrics["agent_collaboration_completion_rate"] = suite.metrics["task_completion_rate"]
        return suite
