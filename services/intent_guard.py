"""Read-only minimum contract admission; not an understanding/authentication judge."""
from collections.abc import Mapping
from copy import deepcopy
from types import MappingProxyType
import re

from pydantic import ValidationError

from models.intent_guard_result import (
    IntentGuardObservation, IntentGuardResult, IntentMetadata, IntentViolation,
)
from models.llm_intent_schema import HardConstraints, LLMIntentProposal
from models.query_intent_schema import NaturalLanguageRequest, ValidatedUserIntent


class CategoryRegistry:
    """Explicit server taxonomy translations, NOT aliases or query parsing."""
    DEFAULT = MappingProxyType({'phone': '手机', 'laptop': '笔记本',
                               'tablet': '平板', 'headphone': '耳机'})

    def __init__(self, mapping: Mapping[str, str] | None = None):
        values = dict(self.DEFAULT if mapping is None else mapping)
        if not values or any(type(k) is not str or re.fullmatch(r'[a-z][a-z0-9_]{0,63}', k) is None
                             or type(v) is not str or not v or v != v.strip() or len(v) > 128
                             for k, v in values.items()):
            raise ValueError('CATEGORY_REGISTRY_INVALID')
        if len(set(values.values())) != len(values):
            raise ValueError('CATEGORY_REGISTRY_DUPLICATE_TARGET')
        self.mapping = MappingProxyType(values)


def _violation(code, field):
    return IntentViolation(code=code, field=field)


def _schema_violations(exc: ValidationError):
    violations = []
    for error in exc.errors(include_input=False, include_context=False, include_url=False):
        loc = error['loc']
        if loc and loc[0] == 'task_type':
            code, field = 'INVALID_TASK_TYPE', 'task_type'
        elif loc and loc[0] in ('need_clarification', 'clarification_reason'):
            code, field = 'INVALID_CLARIFICATION_STATE', 'clarification'
        elif (loc and loc[0] == 'hard_constraints'
              and (len(loc) == 1 or loc[1] in ('price_min', 'price_max'))):
            # The existing schema's relationship validator has two fixed messages.
            # Inspect in memory only; never log or return arbitrary error messages.
            if error['msg'] == 'Value error, BRAND_CONFLICT':
                code, field = 'CONFLICTING_BRAND_CONSTRAINT', 'brands'
            elif len(loc) > 1 or error['msg'] == 'Value error, PRICE_RANGE_CONFLICT':
                code, field = 'INVALID_PRICE_CONSTRAINT', 'price'
            else:
                code, field = 'INVALID_PROPOSAL_SCHEMA', 'proposal'
        elif not loc and error['msg'] in ('Value error, CLARIFICATION_REASON_MISMATCH',
                                          'Value error, CLARIFICATION_REQUIRED'):
            code, field = 'INVALID_CLARIFICATION_STATE', 'clarification'
        else:
            code, field = 'INVALID_PROPOSAL_SCHEMA', 'proposal'
        violation = _violation(code, field)
        if violation not in violations:
            violations.append(violation)
    return violations[:16]


class IntentGuard:
    def __init__(self, category_registry: CategoryRegistry | None = None):
        self.categories = category_registry if category_registry is not None else CategoryRegistry()

    @staticmethod
    def _failure(violations, *, case_id, available, reason=None):
        code = 'INTENT_NEEDS_CLARIFICATION' if reason is not None else 'INTENT_GUARD_FAILED'
        return IntentGuardResult(success=False, violations=violations, validated_intent=None,
            error_code=code, metadata=None, needs_clarification=reason is not None,
            clarification_reason=reason, observation=IntentGuardObservation(case_id=case_id,
                proposal_available=available, guard_pass=False, error_code=code))

    def validate(self, proposal: LLMIntentProposal, request: NaturalLanguageRequest,
                 *, case_id: str = 'isolated') -> IntentGuardResult:
        # Validate IDs before doing work; invalid observer configuration is a
        # caller programming error, not an invented ordinary no-history outcome.
        IntentGuardObservation(case_id=case_id, proposal_available=False,
                               guard_pass=False, error_code='INTENT_GUARD_FAILED')
        if isinstance(proposal, LLMIntentProposal):
            models = [(proposal, LLMIntentProposal)]
            hard = getattr(proposal, 'hard_constraints', None)
            if isinstance(hard, HardConstraints):
                models.append((hard, HardConstraints))
            if any(set(instance.__dict__) - set(schema.model_fields) or instance.model_extra
                   for instance, schema in models):
                return self._failure([_violation('INVALID_PROPOSAL_SCHEMA', 'proposal')],
                                     case_id=case_id, available=False)
        try:
            payload = proposal.model_dump(warnings=False) if isinstance(proposal, LLMIntentProposal) else proposal
            value = LLMIntentProposal.model_validate(deepcopy(payload))
        except ValidationError as exc:
            return self._failure(_schema_violations(exc), case_id=case_id, available=False)
        try:
            if not isinstance(request, NaturalLanguageRequest):
                return self._failure([_violation('INVALID_REQUEST', 'request')], case_id=case_id, available=True)
            request = NaturalLanguageRequest.model_validate(request.model_dump(warnings=False))
        except ValidationError:
            return self._failure([_violation('INVALID_REQUEST', 'request')], case_id=case_id, available=True)

        violations = []
        if value.task_type == 'unknown':
            violations.append(_violation('UNSUPPORTED_TASK', 'task_type'))
        if value.need_clarification != (value.task_type == 'clarification'):
            violations.append(_violation('INVALID_CLARIFICATION_STATE', 'clarification'))
        if value.clarification_reason is not None and not value.clarification_reason.strip():
            violations.append(_violation('INVALID_CLARIFICATION_STATE', 'clarification'))
        if any(c not in self.categories.mapping for c in value.categories) or (
                value.task_type == 'recommend' and not value.categories):
            violations.append(_violation('UNKNOWN_CATEGORY', 'categories'))
        # No guessing free-form exclusions into legacy feature predicates.
        if value.negative_constraints:
            violations.append(_violation('UNMAPPABLE_NEGATIVE_CONSTRAINT', 'features'))
        groups = (value.categories, value.hard_constraints.brands,
                  value.hard_constraints.excluded_brands, value.soft_preferences,
                  value.negative_constraints, value.occasion)
        if any(any(term != term.strip() for term in group)
               or len({term.casefold() for term in group}) != len(group) for group in groups):
            violations.append(_violation('INVALID_TERM_CONSTRAINT', 'proposal'))
        if violations:
            return self._failure(violations, case_id=case_id, available=True)
        if value.task_type == 'clarification':
            return self._failure([_violation('NEEDS_CLARIFICATION', 'clarification')],
                case_id=case_id, available=True, reason=value.clarification_reason)
        intent, metadata = self._convert(value, request)
        return IntentGuardResult(success=True, violations=[], validated_intent=intent,
            error_code=None, metadata=metadata, observation=IntentGuardObservation(
                case_id=case_id, proposal_available=True, guard_pass=True, error_code=None))

    def _convert(self, value, request):
        hard = value.hard_constraints
        intent = ValidatedUserIntent(raw_query=request.message, effective_query=request.message,
            categories=[self.categories.mapping[c] for c in value.categories],
            brands=list(hard.brands), excluded_brands=list(hard.excluded_brands),
            price_min=hard.price_min, price_max=hard.price_max, confidence=value.confidence,
            positive_features=[], negative_features=[], occasion=None, source='LLM')
        metadata = IntentMetadata(soft_preferences=list(value.soft_preferences), occasion=list(value.occasion))
        return intent, metadata
