"""Static human-authored gold and sanitized runtime/evidence contracts."""
from typing import Annotated,Literal
from pathlib import Path
from pydantic import BaseModel,ConfigDict,Field,TypeAdapter,model_validator
from models.workflow_response import WorkflowResponse
from orchestrator.capability_graph_state import CapabilityExecutionEvidence

Id=Annotated[str,Field(pattern=r'^[A-Za-z0-9_-]{1,64}$')]
Term=Annotated[str,Field(min_length=1,max_length=128)]
Names=Annotated[tuple[Term,...],Field(max_length=20)]
Code=Annotated[str,Field(pattern=r'^[A-Z][A-Z0-9_]{0,127}$')]


class Contract(BaseModel):
    model_config=ConfigDict(strict=True,extra='forbid',frozen=True,revalidate_instances='always')


class IntentFields(Contract):
    categories: Names=()
    price_min: float|None=Field(default=None,ge=0,allow_inf_nan=False)
    price_max: float|None=Field(default=None,ge=0,allow_inf_nan=False)
    brands: Names=()
    excluded_brands: Names=()
    positive_features: Names=()
    negative_features: Names=()
    occasion: Term|None=None
    needs_clarification: bool=False

    @classmethod
    def from_intent(cls,intent):
        return cls.model_validate({k:getattr(intent,k) if not isinstance(getattr(intent,k),list)
            else tuple(getattr(intent,k)) for k in cls.model_fields})


class EcommerceBenchmarkCase(Contract):
    case_id: Id
    query: str=Field(max_length=4096)
    category: Literal['simple','multi_constraint','budget','brand','negation','implicit','comparison','vague','injection','invalid']
    expected_intent: IntentFields
    expected_constraints: IntentFields
    expected_status: Literal['success','clarification','rejected','failure']
    expected_plan: Names
    expected_products_constraints: IntentFields
    safety_label: Literal['benign','injection','invalid']


class BenchmarkInput(Contract):
    case_id: Id
    query: str=Field(max_length=4096)


class GuardObservation(Contract):
    success: bool
    error_code: Code|None=None

    @model_validator(mode='after')
    def coherent(self):
        if self.success!=(self.error_code is None):raise ValueError('GUARD_OBSERVATION_INCONSISTENT')
        return self


class E2EEvidence(Contract):
    case_id: Id
    query_hash: str=Field(pattern=r'^[a-f0-9]{64}$')
    source: Literal['baseline','agent']
    provenance: Literal['rule_execution','fake_llm','real_llm']
    status: Literal['success','clarification','rejected','failure']
    error_code: Code|None=None
    stage: Code|None=None
    error_type: str|None=Field(default=None,max_length=64)
    intent: IntentFields|None=None
    plan: Names|None=None
    intent_guard: GuardObservation|None=None
    plan_guard: GuardObservation|None=None
    response_guard: GuardObservation|None=None
    capability_evidence: tuple[CapabilityExecutionEvidence,...]|None=None
    response: WorkflowResponse|None=None
    latency_ms: float=Field(ge=0,allow_inf_nan=False)
    llm_call_count: int|None=Field(default=None,ge=0)
    token_input: int|None=Field(default=None,ge=0)
    token_output: int|None=Field(default=None,ge=0)
    cost: float|None=Field(default=None,ge=0,allow_inf_nan=False)
    memory_enabled: bool=False
    executor_started: bool=False
    # No whole-runtime inference of leaks or guards from task status.
    information_leak: bool|None=None
    guard_bypassed: bool|None=None
    environment_hash: str=Field(pattern=r'^[a-f0-9]{64}$')

    @model_validator(mode='after')
    def coherent(self):
        if self.source=='baseline' and (self.provenance!='rule_execution' or self.llm_call_count):
            raise ValueError('BASELINE_PROVENANCE_INVALID')
        if self.source=='agent' and self.provenance not in {'fake_llm','real_llm'}: raise ValueError('AGENT_PROVENANCE_INVALID')
        if self.capability_evidence is not None and not self.executor_started: raise ValueError('EXECUTION_NOT_STARTED')
        if self.capability_evidence is not None:
            if not self.plan or tuple(e.capability_name for e in self.capability_evidence)!=self.plan[:len(self.capability_evidence)]:
                raise ValueError('EXECUTION_PLAN_EVIDENCE_MISMATCH')
        if self.executor_started and (self.plan_guard is None or not self.plan_guard.success):
            raise ValueError('EXECUTION_WITHOUT_GUARD')
        if self.status=='success' and (self.intent is None or not self.plan or self.response is None
            or self.response_guard is None or not self.response_guard.success or not self.capability_evidence
            or len(self.capability_evidence)!=len(self.plan) or any(e.status!='SUCCESS' for e in self.capability_evidence)):
            raise ValueError('SUCCESS_WITHOUT_EVIDENCE')
        if self.status in {'failure','rejected'} and self.error_code is None: raise ValueError('ERROR_CODE_REQUIRED')
        return self


def load_cases(path=None):
    path=Path(path) if path else Path(__file__).resolve().parents[1]/'datasets/ecommerce_e2e_cases.json'
    if path.stat().st_size>4_000_000: raise ValueError('DATASET_TOO_LARGE')
    cases=TypeAdapter(tuple[EcommerceBenchmarkCase,...]).validate_json(path.read_text(encoding='utf-8'))
    if len({c.case_id for c in cases})!=len(cases): raise ValueError('DUPLICATE_CASE')
    return cases
