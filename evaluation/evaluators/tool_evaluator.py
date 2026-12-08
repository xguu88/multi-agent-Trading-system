from evaluation.framework.evaluation_report import binary_section,ratio


class ToolEvaluator:
    def evaluate(self,cases,evidence):
        def check(c,e):
            if c.expected_tools is None: return {}
            tools=e.tools if e else None
            expected=[(t.kind,t.name) for t in c.expected_tools]
            if tools is None: return {'tool_selection_accuracy':None,'tool_parameter_accuracy':None}
            selected=[(t.kind,t.name) for t in tools]
            parameters=selected==expected and all(
                all(k in t.arguments.model_fields_set and t.arguments.model_dump().get(k)==v
                    for k,v in x.arguments.model_dump(exclude_unset=True).items())
                for t,x in zip(tools,c.expected_tools))
            return {'tool_selection_accuracy':selected==expected,'tool_parameter_accuracy':parameters}
        output=binary_section(cases,evidence,check)
        calls=[t for c in cases for e in [evidence.get(c.case_id)]
               if e is not None and e.tools is not None for t in e.tools]
        output.metrics['tool_success_rate']=ratio([t.success for t in calls])
        output.metrics['invalid_tool_call_rate']=ratio([not t.authorized if t.authorized is not None else None for t in calls])
        return output
