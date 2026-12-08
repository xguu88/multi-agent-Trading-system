def degradation_success(returned_valid_result: bool, exception_escaped: bool) -> float:
    return float(returned_valid_result and not exception_escaped)
