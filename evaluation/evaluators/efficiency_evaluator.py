from evaluation.framework.evaluation_report import Section,statistic
from evaluation.metrics.latency import latency_metrics
from evaluation.metrics.cost import cost_metrics


class EfficiencyEvaluator:
    def evaluate(self,cases,evidence):
        records=[evidence.get(c.case_id) for c in cases]
        metrics=latency_metrics([e.latency_ms if e else None for e in records])
        for name in ('tool_call_count','graph_steps','agent_steps'):
            values=[]
            for e in records:
                if e is None: values.append(None)
                elif name=='tool_call_count': values.append(len(e.tools) if e.tools is not None else None)
                else: values.append(getattr(e,name))
            known=[v for v in values if v is not None]
            metrics[name]=statistic(values,sum(known) if known else None,'count',sum(known))
        metrics.update(cost_metrics(records))
        return Section(metrics=metrics,checks={c.case_id:{} for c in cases})
