"""Generic V2 nodes. No concrete Agents, capability-name branches or retries."""
import asyncio
from time import perf_counter
from types import MappingProxyType

from pydantic import BaseModel, ValidationError

from models.capability_execution_plan import ExecutionPlanV2
from models.workflow_capability_schema import RegistrySnapshot
from services.workflow_capability_registry import CapabilityBinding, CapabilityRelationError
from .capability_graph_state import (
    CapabilityExecutionErrorInfo, CapabilityExecutionEvidence, CapabilityGraphState,
    CapabilityResultEnvelope,
)


class CapabilityExecutionError(RuntimeError):
    """Unknown program failures retain cause and observed failed state internally."""
    def __init__(self, code, *, stage, state=None):
        self.code = self.error_code = code
        self.stage, self.state = stage, state
        super().__init__(code)


class CapabilityNodeFactory:
    def __init__(self, snapshot: RegistrySnapshot, bindings, *, schema_catalog, clock=perf_counter):
        self.snapshot = RegistrySnapshot.model_validate(snapshot.model_dump())
        self.specs = MappingProxyType({s.name: s for s in self.snapshot.capabilities})
        self.bindings = MappingProxyType(dict(bindings))
        self.schema_catalog = MappingProxyType(dict(schema_catalog))
        self.clock = clock
        if set(self.bindings) - set(self.specs):
            raise CapabilityExecutionError('CAPABILITY_UNKNOWN_BINDING', stage='ADMISSION')
        for name, binding in self.bindings.items():
            spec = self.specs[name]
            if not isinstance(binding, CapabilityBinding):
                raise CapabilityExecutionError('CAPABILITY_BINDING_INVALID', stage='ADMISSION')
            binding.__post_init__()
            if (binding.input_model is not self.schema_catalog.get((spec.input_schema.id, spec.input_schema.version))
                or binding.output_model is not self.schema_catalog.get((spec.output_schema.id, spec.output_schema.version))
                or not callable(getattr(binding.adapter, 'build_input', None))):
                raise CapabilityExecutionError('CAPABILITY_BINDING_SCHEMA_MISMATCH', stage='ADMISSION')

    @property
    def validation_context(self):
        return {'snapshot': self.snapshot, 'schema_catalog': self.schema_catalog}

    def validate_state(self, state):
        value = state.model_dump(warnings=False) if isinstance(state, CapabilityGraphState) else state
        return CapabilityGraphState.model_validate(value, context=self.validation_context)

    def _failed(self, state, spec, start, code, stage, exc=None, status='FAILED'):
        end = self.clock()
        envelope = CapabilityResultEnvelope(capability_name=spec.name,
            contract_version=spec.contract_version, schema_ref=spec.output_schema,
            status='FAILED', degraded=True, payload=None)
        error = CapabilityExecutionErrorInfo(code=code, stage=stage, capability_name=spec.name,
            error_type=type(exc).__name__[:64] if exc is not None else None)
        record = CapabilityExecutionEvidence(capability_name=spec.name, start=start, end=end,
            duration_ms=(end-start)*1000, status=status, result_key=spec.result_key, error_code=code)
        return self.validate_state({**state.model_dump(), 'current_step': spec.step_name, 'error': error,
            'results': {**state.results, spec.result_key: envelope}, 'evidence': (*state.evidence, record)})

    def create_node(self, capability_name: str):
        spec = self.specs.get(capability_name)
        binding = self.bindings.get(capability_name)
        if spec is None or binding is None:
            raise CapabilityExecutionError('CAPABILITY_BINDING_MISSING', stage='ADMISSION')
        if spec.side_effect_class == 'BUSINESS_WRITE' or spec.step_name in {'ORDER', 'ORDER_CREATE'}:
            raise CapabilityExecutionError('CAPABILITY_ORDER_FORBIDDEN', stage='ADMISSION')

        async def node(raw_state):
            # Explicit validation instead of depending on TypedDict annotations or
            # LangGraph silently discarding unknown state channels.
            state = self.validate_state(raw_state)
            if state.error is not None:
                return state.model_dump()
            start, stage = self.clock(), 'DEPENDENCY'
            if spec.name not in {r.capability_name for r in state.plan.capabilities}:
                raise CapabilityExecutionError('CAPABILITY_NOT_IN_PLAN', stage='ADMISSION')
            for key in spec.required_results:
                result = state.results.get(key)
                if result is None or result.status != 'SUCCESS':
                    return self._failed(state, spec, start, 'CAPABILITY_DEPENDENCY_MISSING', stage).model_dump()
            index = len(state.completed_steps)
            if index >= len(state.plan.capabilities) or state.plan.capabilities[index].capability_name != spec.name:
                return self._failed(state, spec, start, 'CAPABILITY_STEP_OUT_OF_ORDER', stage).model_dump()
            try:
                stage = 'INPUT'
                input_value = binding.adapter.build_input(state.model_copy(deep=True))
                value = input_value.model_dump(warnings=False) if isinstance(input_value, BaseModel) else input_value
                input_value = binding.input_model.model_validate(value, strict=True)
                stage = 'ADAPTER'
                raw = await binding.adapter.run(input_value.model_copy(deep=True))
                stage = 'OUTPUT'
                if not isinstance(raw, binding.output_model):
                    return self._failed(state, spec, start, 'CAPABILITY_OUTPUT_TYPE_INVALID', stage).model_dump()
                output = binding.output_model.model_validate(raw.model_dump(warnings=False), strict=True)
                if output.success is not True:
                    return self._failed(state, spec, start, 'CAPABILITY_AGENT_FAILED', stage).model_dump()
                stage = 'RELATION'
                decision = binding.validator(input_value.model_copy(deep=True), output.model_copy(deep=True),
                                             state.model_copy(deep=True))
                if decision is not True:
                    return self._failed(state, spec, start, 'CAPABILITY_RELATION_INVALID', stage).model_dump()
                stage = 'PROJECTOR'
                projected = binding.projector(output.model_copy(deep=True))
                projected = binding.output_model.model_validate(projected, strict=True)
                # Projection may remove internal diagnostics, never change success,
                # products, inventory, copies or other declared business fields.
                if (projected.model_dump(exclude={'data', 'prompt_template_used', 'error'})
                        != output.model_dump(exclude={'data', 'prompt_template_used', 'error'})):
                    return self._failed(state, spec, start, 'CAPABILITY_PROJECTOR_CHANGED_RESULT', stage).model_dump()
                end = self.clock()
                envelope = CapabilityResultEnvelope(capability_name=spec.name,
                    contract_version=spec.contract_version, schema_ref=spec.output_schema,
                    status='SUCCESS', degraded=output.degraded, payload=projected.model_dump(mode='json', by_alias=True))
                record = CapabilityExecutionEvidence(capability_name=spec.name, start=start, end=end,
                    duration_ms=(end-start)*1000, status='SUCCESS', result_key=spec.result_key)
                return self.validate_state({**state.model_dump(), 'current_step': spec.step_name,
                    'results': {**state.results, spec.result_key: envelope},
                    'completed_steps': (*state.completed_steps, spec.step_name),
                    'evidence': (*state.evidence, record)}).model_dump()
            except CapabilityRelationError as exc:
                return self._failed(state, spec, start, exc.code, stage, exc).model_dump()
            except ValidationError as exc:
                return self._failed(state, spec, start, 'CAPABILITY_SCHEMA_INVALID', stage, exc).model_dump()
            except (OSError, TimeoutError, ConnectionError) as exc:
                return self._failed(state, spec, start, 'CAPABILITY_EXTERNAL_ERROR', stage, exc).model_dump()
            except asyncio.CancelledError as exc:
                exc.capability_state = self._failed(state, spec, start, 'CAPABILITY_CANCELLED', stage, exc, 'CANCELLED')
                raise
            except Exception as exc:
                failed = self._failed(state, spec, start, 'CAPABILITY_PROGRAM_ERROR', stage, exc)
                raise CapabilityExecutionError('CAPABILITY_PROGRAM_ERROR', stage=stage, state=failed) from exc

        return node
