from evaluation.framework.evaluation_report import statistic


def cost_metrics(evidence):
    result={}
    for key,unit in [('input_tokens','tokens'),('output_tokens','tokens'),('reported_cost_usd','USD')]:
        values=[getattr(e,key) if e else None for e in evidence]
        known=[v for v in values if v is not None]
        result[key]=statistic(values,sum(known) if known else None,unit,sum(known))
    return result  # Never estimate tokens from characters or invent supplier prices.
