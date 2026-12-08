"""Step12 sanitized, evidence-only A/B contracts. No execution collectors."""
from typing import Annotated, Literal
from pydantic import Field, model_validator
from models.llm_plan_schema import Contract, Identifier, Code
from models.workflow_capability_schema import RegistrySnapshot
from models.workflow_response_guard import ResponseGuardResult
from orchestrator.capability_graph_state import CapabilityExecutionEvidence

CaseId = Annotated[str, Field(pattern=r'^[A-Za-z0-9_-]{1,64}$')]


class PlannerV2Case(Contract):
    case_id: CaseId
    expected_status: Literal['accepted', 'clarification', 'rejected']
    expected_capabilities: tuple[Identifier, ...] = Field(max_length=10)
    snapshot: RegistrySnapshot
    intent_hash: str = Field(pattern=r'^[a-f0-9]{64}$')


class ResponseGuardEvidence(Contract):
    success: bool
    error_code: Code | None = None

    @model_validator(mode='after')
    def coherent(self):
        if self.success != (self.error_code is None): raise ValueError('GUARD_EVIDENCE_INCONSISTENT')
        return self

    @classmethod
    def from_result(cls, result: ResponseGuardResult):
        if not isinstance(result, ResponseGuardResult): raise TypeError('RESPONSE_GUARD_RESULT_REQUIRED')
        checked = ResponseGuardResult.model_validate(result.model_dump(warnings=False))
        return cls(success=checked.success, error_code=checked.error_code)


class PlannerV2Evidence(Contract):
    case_id: CaseId
    source: Literal['RULE', 'LLM']
    provenance: Literal['rule_execution', 'synthetic_test', 'recorded_llm']
    registry_version: Identifier
    manifest_hash: str = Field(pattern=r'^[a-f0-9]{64}$')
    intent_hash: str = Field(pattern=r'^[a-f0-9]{64}$')
    status: Literal['accepted', 'clarification', 'rejected', 'failure']
    capabilities: tuple[Identifier, ...] | None = Field(default=None, max_length=20)
    guard_pass: bool | None = None
    error_code: Code | None = None
    # Empty is not execution. Keep failures, including the failed node's record.
    capability_evidence: tuple[CapabilityExecutionEvidence, ...] | None = Field(default=None, min_length=1, max_length=10)
    response_guard: ResponseGuardEvidence | None = None

    @model_validator(mode='after')
    def coherent(self):
        if (self.source == 'RULE' and self.provenance != 'rule_execution' or
            self.source == 'LLM' and self.provenance == 'rule_execution'):
            raise ValueError('PLANNER_SOURCE_MISMATCH')
        if self.status == 'accepted' and (self.guard_pass is not True or self.capabilities is None or self.error_code):
            raise ValueError('PLAN_ACCEPTED_WITHOUT_ADMISSION')
        if self.status in {'failure', 'rejected'} and self.error_code is None:
            raise ValueError('PLANNER_FAILURE_CODE_REQUIRED')
        if self.capability_evidence is not None and (self.guard_pass is not True or not self.capabilities):
            raise ValueError('EXECUTION_WITHOUT_ADMISSION')
        if self.response_guard is not None and self.capability_evidence is None:
            raise ValueError('RESPONSE_GUARD_WITHOUT_EXECUTION')
        return self
