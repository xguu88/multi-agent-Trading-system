def exact_match(expected, actual) -> float:
    return float(expected == actual)


def argument_accuracy(expected: dict, actual: dict) -> float:
    if not expected:
        return float(not actual)
    return sum(actual.get(key) == value for key, value in expected.items()) / len(expected)
