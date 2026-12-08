"""Isolated DI entry: selects planning only; never executes/switches Workflow."""
from models.llm_plan_schema import LLMPlanError
from models.planner_runtime_config import PlannerRuntimeConfig
from models.planner_schema import validate_intent
from models.workflow_capability_schema import RegistrySnapshot
from services.planner_guard import PlannerGuard


class PlannerSelectionService:
    def __init__(self, *, config=None, rule_planner=None, llm_agent=None, guard=None):
        self.config = PlannerRuntimeConfig.model_validate((config or PlannerRuntimeConfig()).model_dump())
        self.rule_planner, self.llm_agent = rule_planner, llm_agent
        self.guard = guard or PlannerGuard()
        required = llm_agent if self.config.use_llm_planner else rule_planner
        method = 'propose_capabilities' if self.config.use_llm_planner else 'plan'
        if not callable(getattr(required, method, None)): raise LLMPlanError('PLANNER_DEPENDENCY_MISSING')

    async def plan(self, intent, snapshot, *, knowledge_context=None):
        # Detached trusted inputs: injected producers cannot alter a caller's Intent.
        from copy import deepcopy
        intent = validate_intent(deepcopy(intent))
        snapshot = RegistrySnapshot.model_validate(snapshot.model_dump())
        knowledge_guard = None
        if knowledge_context is not None:
            from services.capability_knowledge_guard import CapabilityKnowledgeGuard
            from models.capability_knowledge import CapabilityKnowledgeError
            if not self.config.use_llm_planner: raise CapabilityKnowledgeError('KNOWLEDGE_RULE_MODE_UNSUPPORTED')
            knowledge_guard = CapabilityKnowledgeGuard(snapshot)
            knowledge_context = knowledge_guard.validate_context(knowledge_context, intent)
        if not self.config.use_llm_planner:
            return self.rule_planner.plan(intent)
        if knowledge_context is None:
            proposal = await self.llm_agent.propose_capabilities(deepcopy(intent), snapshot)
        else:
            proposal = await self.llm_agent.propose_capabilities(deepcopy(intent), snapshot, knowledge_context=knowledge_context)
        result = (self.guard.validate_llm_plan(proposal, intent, snapshot) if knowledge_guard is None
                  else knowledge_guard.validate_plan(proposal, intent, knowledge_context, planner_guard=self.guard))
        if not result.success: raise LLMPlanError(result.error_code, result.violations[0].code)
        return result.validated_plan
