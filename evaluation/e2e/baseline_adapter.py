"""Untouched Rule Query/Planner. Only a lossless V2 plan projection."""
from dataclasses import dataclass
from models.query_intent_schema import ValidatedUserIntent
from models.planner_schema import ExecutionPlan
from services.query_planner import PlannerError


@dataclass(frozen=True)
class PreparedDecision:
    status: str
    intent: ValidatedUserIntent|None=None
    plan: tuple[str,...]|None=None
    error_code: str|None=None
    stage: str|None=None
    intent_guard: object|None=None
    llm_call_count: int=0
    memory_enabled: bool=False


class BaselineAdapter:
    def __init__(self,query_agent,rule_planner,snapshot):
        self.query_agent,self.planner,self.snapshot=query_agent,rule_planner,snapshot

    async def run(self,request):
        result=await self.query_agent.run(request={'message':request.query})
        if not result.success:
            code=result.error_code or 'QUERY_PARSE_FAILED'
            return PreparedDecision('rejected' if code in {'QUERY_EMPTY','QUERY_TOO_LONG'} else 'failure',error_code=code,stage='QUERY')
        intent=result.data['intent']
        if intent.needs_clarification: return PreparedDecision('clarification',intent=intent,stage='QUERY')
        try: plan=self.planner.plan(intent)
        except PlannerError as exc: return PreparedDecision('rejected',intent=intent,error_code=exc.code,stage='PLANNER')
        bystep={s.step_name:s.name for s in self.snapshot.capabilities}
        return PreparedDecision('ready',intent,tuple(bystep[s.step_name.value] for s in plan.steps))
