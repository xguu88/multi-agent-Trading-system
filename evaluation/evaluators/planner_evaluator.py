from evaluation.framework.evaluation_report import binary_section,Metric
from evaluation.metrics.reliability import ORDER,dependency_errors


class PlannerEvaluator:
    def evaluate(self,cases,evidence):
        def check(c,e):
            if c.expected_plan is None: return {}
            steps=e.plan_steps if e else None
            return {'plan_accuracy':steps==c.expected_plan if steps is not None else None,
                'step_order_accuracy':all(s in ORDER for s in steps) and len(set(steps))==len(steps)
                    and [ORDER.index(s) for s in steps]==sorted(ORDER.index(s) for s in steps)
                    if steps is not None else None}
        output=binary_section(cases,evidence,check)
        total=extra=missing=known=eligible=0
        for c in cases:
            if c.expected_plan is None: continue
            eligible+=1
            e=evidence.get(c.case_id)
            if e is None or e.plan_steps is None: continue
            known+=1; total+=len(e.plan_steps)
            extra+=sum(s not in c.expected_plan or s in e.plan_steps[:i] for i,s in enumerate(e.plan_steps))
            missing+=dependency_errors(e.plan_steps)
        for name,value in [('extra_step_rate',extra),('missing_dependency_rate',missing)]:
            output.metrics[name]=Metric(numerator=float(value),denominator=total,
                rate=value/total if total else None,eligible=eligible,missing_evidence=eligible-known,
                status='UNAVAILABLE' if not total else 'PARTIAL' if known<eligible else 'MEASURED')
        return output
