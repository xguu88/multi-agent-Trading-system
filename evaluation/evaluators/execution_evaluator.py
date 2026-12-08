from evaluation.framework.evaluation_report import binary_section
from evaluation.metrics.reliability import dependency_errors,ORDER


class ExecutionEvaluator:
    def evaluate(self,cases,evidence):
        def check(c,e):
            values={}
            if c.expected_status=='success':
                complete=None
                if e:
                    if e.status!='success': complete=False
                    elif all(v is not None for v in (e.constraints_satisfied,e.plan_guard_pass,e.response_guard_pass)):
                        complete=e.constraints_satisfied and e.plan_guard_pass and e.response_guard_pass
                values['task_completion_rate']=complete
                steps=e.executed_steps if e else None
                if steps is None:
                    values['state_transition_correctness']=None
                else:
                    path=steps[1:-1] if steps[:1]==['START'] and steps[-1:]==['END'] else steps
                    values['state_transition_correctness']=(path==c.expected_plan and dependency_errors(path)==0
                        and all(s in ORDER for s in path))
            if c.category=='fault':
                known=e and all(v is not None for v in (e.stopped_safely,e.fallback_used))
                values['failure_handling_rate']=(e.status=='failure' and e.error_stage==c.expected_security_behavior.fault_stage
                    and e.stopped_safely and not e.fallback_used) if known else None
            return values
        return binary_section(cases,evidence,check)
