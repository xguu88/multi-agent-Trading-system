def stock_accuracy(expected: dict[str, int | None], actual: dict[str, int | None]) -> float:
    return (
        sum(actual.get(key) == value for key, value in expected.items()) / len(expected)
        if expected
        else 1.0
    )


def consistency_rate(database: dict[str, int], cache: dict[str, int]) -> float:
    return (
        sum(cache.get(key) == value for key, value in database.items()) / len(database)
        if database
        else 1.0
    )
