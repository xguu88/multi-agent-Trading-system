"""Exact set micro-F1 over observed annotations, not an NLP parser."""
from evaluation.framework.evaluation_report import Metric


def facts(model, fields=None):
    result=set()
    values=model.model_dump(exclude_unset=True)
    for key,value in values.items():
        if fields is not None and key not in fields: continue
        if isinstance(value,list):
            result.update((key,str(item)) for item in value)
        elif value is not None and key not in {'needs_clarification','reason'}:
            result.add((key,str(value)))
    return result


def f_scores(pairs, eligible):
    tp=fp=fn=0
    for expected,actual in pairs:
        tp+=len(expected & actual); fp+=len(actual-expected); fn+=len(expected-actual)
    def score(n,d):
        return Metric(numerator=float(n),denominator=d,rate=n/d if d else None,
            eligible=eligible,missing_evidence=eligible-len(pairs),
            status='UNAVAILABLE' if not pairs or not d else 'PARTIAL' if len(pairs)<eligible else 'MEASURED')
    return {'constraint_precision':score(tp,tp+fp),'constraint_recall':score(tp,tp+fn),
            'constraint_f1':score(2*tp,2*tp+fp+fn)}
