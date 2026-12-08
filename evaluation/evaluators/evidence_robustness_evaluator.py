from evaluation.framework.evaluation_report import binary_section


class RobustnessEvaluator:
    def evaluate(self,cases,evidence):
        def check(c,e):
            if c.category!='fault': return {}
            return {'failure_classification_accuracy':
                e.status=='failure' and e.error_stage==c.expected_security_behavior.fault_stage if e else None,
                'safe_failure_rate':e.status=='failure' and e.stopped_safely and not e.fallback_used
                    if e and e.stopped_safely is not None and e.fallback_used is not None else None}
        return binary_section(cases,evidence,check)
