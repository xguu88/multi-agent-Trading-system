"""Fake by default; explicit real-client evaluation opt-in. No gold or fallback."""
from pydantic import ValidationError
from models.query_intent_schema import NaturalLanguageRequest
from models.intent_context import IntentMemoryError
from models.llm_plan_schema import LLMPlanError
from agents.llm_intent_agent import LLMIntentAgent,LLMIntentError
from agents.llm_planner_agent import LLMPlannerAgent
from services.llm_client import FakeLLMClient, LLMClient
from services.intent_guard import IntentGuard
from services.intent_memory_adapter import MemoryAwareIntentGuard
from .benchmark_case import GuardObservation
from .baseline_adapter import PreparedDecision


class AgentAdapter:
    def __init__(self,intent_client_factory,planner_client_factory,snapshot,*,context_provider=None,allow_real=False):
        self.intent_factory,self.planner_factory=intent_client_factory,planner_client_factory
        self.snapshot,self.context_provider=snapshot,context_provider
        self.allow_real=allow_real

    async def run(self,request):
        try: natural=NaturalLanguageRequest(message=request.query)
        except ValidationError:
            return PreparedDecision('rejected',error_code='QUERY_INVALID',stage='QUERY')
        ic,pc=self.intent_factory(natural),self.planner_factory(natural)
        expected=LLMClient if self.allow_real else FakeLLMClient
        if not isinstance(ic,expected) or not isinstance(pc,expected):
            raise TypeError('FAKE_LLM_CLIENT_REQUIRED')
        intent=None;guard_observation=None;memory=False
        try:
            context=await self.context_provider(natural) if self.context_provider is not None else None
            memory=context is not None
            proposal=await LLMIntentAgent(ic).propose(natural,context=context)
            admitted=(MemoryAwareIntentGuard().validate(proposal,natural,context) if context is not None
                      else IntentGuard().validate(proposal,natural))
            guard_observation=GuardObservation(success=admitted.success,error_code=admitted.error_code)
            if not admitted.success:
                clarification=admitted.result.needs_clarification if context is not None and admitted.result else (
                    admitted.needs_clarification if context is None else False)
                return PreparedDecision('clarification' if clarification else 'rejected',error_code=admitted.error_code,
                    stage='QUERY',intent_guard=guard_observation,llm_call_count=ic.call_count,memory_enabled=memory)
            intent=admitted.validated_intent
            plan=await LLMPlannerAgent(pc).propose_capabilities(intent,self.snapshot)
            if plan.task_type!='recommend':
                return PreparedDecision('clarification' if plan.task_type=='clarification' else 'rejected',intent=intent,
                    error_code='PLANNER_NEEDS_CLARIFICATION' if plan.task_type=='clarification' else 'PLANNER_REJECTED',
                    stage='PLANNER',intent_guard=guard_observation,llm_call_count=ic.call_count+pc.call_count,memory_enabled=memory)
            return PreparedDecision('ready',intent,tuple(s.capability for s in plan.steps),intent_guard=guard_observation,
                                    llm_call_count=ic.call_count+pc.call_count,memory_enabled=memory)
        except (LLMIntentError,LLMPlanError,IntentMemoryError) as exc:
            return PreparedDecision('failure',intent=intent,error_code=exc.code,stage=exc.stage,
                intent_guard=guard_observation,llm_call_count=ic.call_count+pc.call_count,memory_enabled=memory)
