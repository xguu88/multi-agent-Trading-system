from math import floor,ceil
from evaluation.framework.evaluation_report import statistic


def latency_metrics(values):
    known=sorted(v for v in values if v is not None)
    def percentile(p):
        if not known: return None
        index=(len(known)-1)*p
        return known[floor(index)]*(1-index+floor(index))+known[ceil(index)]*(index-floor(index))
    result={'latency_mean':statistic(values,sum(known)/len(known) if known else None,'ms',sum(known))}
    result.update({name:statistic(values,percentile(p),'ms') for name,p in
                   [('latency_p50',.5),('latency_p95',.95),('latency_p99',.99)]})
    return result
