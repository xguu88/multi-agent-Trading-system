"""Step12 untrusted capability selection, never an executable plan."""
import json
from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator
from models.capability_execution_plan import ExecutionPlanV2
from models.workflow_capability_schema import RegistrySnapshot

Identifier = Annotated[str, Field(pattern=r'^[a-z][a-z0-9_]{0,63}$')]
Code = Annotated[str, Field(pattern=r'^[A-Z][A-Z0-9_]{0,127}$')]
FORBIDDEN = frozenset({'order', 'order_create', 'order_modify', 'payment', 'inventory_write', 'database_admin'})


class Contract(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True, revalidate_instances='always')


class LLMPlanStep(Contract):
    capability: Identifier
    purpose: Identifier  # Descriptive label only, NEVER interpreted as instructions.

    @field_validator('capability')
    @classmethod
    def registered(cls, value, info: ValidationInfo):
        snapshot = (info.context or {}).get('snapshot')
        if not isinstance(snapshot, RegistrySnapshot):
            raise ValueError('PLANNER_SNAPSHOT_REQUIRED')
        spec = next((s for s in snapshot.capabilities if s.name == value), None)
        if (value in FORBIDDEN or spec is not None and
            (spec.side_effect_class == 'BUSINESS_WRITE' or spec.step_name in {'ORDER', 'ORDER_CREATE'})):
            raise ValueError('PLANNER_FORBIDDEN_CAPABILITY')
        if spec is None: raise ValueError('PLANNER_UNKNOWN_CAPABILITY')
        return value


class LLMPlanProposal(Contract):
    task_type: Literal['recommend', 'clarification', 'reject']
    steps: tuple[LLMPlanStep, ...] = Field(max_length=10)

    @model_validator(mode='after')
    def snapshot_required(self, info: ValidationInfo):
        if not isinstance((info.context or {}).get('snapshot'), RegistrySnapshot):
            raise ValueError('PLANNER_SNAPSHOT_REQUIRED')
        return self


def parse_llm_plan(value, snapshot):
    # JSON arrays -> immutable tuple is an explicit transport conversion; no
    # string/number/bool coercion. Recheck even model_construct/copy instances.
    if isinstance(value, LLMPlanProposal): value = value.model_dump(mode='json', warnings=False)
    return LLMPlanProposal.model_validate_json(json.dumps(value, ensure_ascii=False, allow_nan=False),
        context={'snapshot': snapshot})


def proposal_schema(snapshot):
    schema = LLMPlanProposal.model_json_schema()
    schema['$defs']['LLMPlanStep']['properties']['capability']['enum'] = [
        s.name for s in snapshot.capabilities if s.name not in FORBIDDEN
        and s.side_effect_class != 'BUSINESS_WRITE' and s.step_name not in {'ORDER', 'ORDER_CREATE'}]
    return schema


class PlanAdmissionMetadata(Contract):
    registry_version: Identifier
    manifest_hash: str = Field(pattern=r'^[a-f0-9]{64}$')
    intent_hash: str = Field(pattern=r'^[a-f0-9]{64}$')
    checks: tuple[Literal['REGISTRY', 'DEPENDENCY', 'EXECUTION_PLAN_GUARD', 'CAPABILITY_V2'], ...] = ()


class LLMPlanViolation(Contract):
    code: Code
    step: Identifier | None = None


class LLMPlanGuardResult(Contract):
    success: bool
    validated_plan: ExecutionPlanV2 | None = None
    violations: tuple[LLMPlanViolation, ...] = Field(default=(), max_length=32)
    metadata: PlanAdmissionMetadata | None = None
    error_code: Code | None = None
    stage: Literal['PLANNER'] = 'PLANNER'
    needs_clarification: bool = False

    @model_validator(mode='after')
    def coherent(self):
        if self.success:
            if self.validated_plan is None or self.metadata is None or self.violations or self.error_code or self.needs_clarification:
                raise ValueError('PLANNER_ADMISSION_INCONSISTENT')
        elif self.validated_plan is not None or not self.violations or self.error_code is None:
            raise ValueError('PLANNER_ADMISSION_INCONSISTENT')
        return self


class LLMPlanError(RuntimeError):
    def __init__(self, code, cause_code=None):
        self.code = self.error_code = code
        self.stage = 'PLANNER'
        self.cause_code = cause_code or code
        super().__init__(code)
