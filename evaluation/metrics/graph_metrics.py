def routing_accuracy(expected_nodes: list[str], actual_nodes: list[str]) -> float:
    expected = set(expected_nodes)
    actual = set(actual_nodes)
    return len(expected & actual) / len(expected) if expected else 1.0


def unnecessary_node_rate(expected_nodes: list[str], actual_nodes: list[str]) -> float:
    unexpected = set(actual_nodes) - set(expected_nodes)
    return len(unexpected) / len(actual_nodes) if actual_nodes else 0.0
