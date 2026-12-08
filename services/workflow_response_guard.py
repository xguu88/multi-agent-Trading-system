"""Read-only final validation with request-local ranked evidence. No external I/O."""
from contextlib import contextmanager
from contextvars import ContextVar
from math import isfinite

from pydantic import BaseModel, ValidationError
from pydantic_core import PydanticSerializationError

from models.workflow_response import WorkflowResponse
from models.workflow_response_guard import (
    GuardViolation, RankedCandidate, ResponseGuardResult, ValidatedWorkflowResponse)


class _Evidence:
    def __init__(self): self.candidates = None


_active_evidence = ContextVar('workflow_ranked_candidate_evidence', default=None)


@contextmanager
def ranked_candidate_scope():
    evidence = _Evidence()
    token = _active_evidence.set(evidence)
    try:
        yield evidence
    finally:
        _active_evidence.reset(token)


def _reference(product):
    value = product.model_dump(warnings=False) if isinstance(product, BaseModel) else product
    if not isinstance(value, dict):
        raise ValueError('CANDIDATE_EVIDENCE_INVALID')
    if not isinstance(value.get('product_id'), str) or not value['product_id'].strip():
        raise ValueError('CANDIDATE_EVIDENCE_INVALID')
    return RankedCandidate.model_validate({'product_id': value.get('product_id'), 'price': value.get('price')})


def record_ranked_candidates(products):
    """Optional isolated Catalog producer; a single immutable publication per request.

    Called before returning mutable Agent output; never saves product facts to
    persistence or logs. ContextVar scope objects are distinct across requests.
    """
    evidence = _active_evidence.get()
    if evidence is None:
        return
    if evidence.candidates is not None:
        raise ValueError('CANDIDATE_EVIDENCE_ALREADY_RECORDED')
    evidence.candidates = tuple(_reference(product) for product in products)


def _payload(value):
    return value.model_dump(warnings=False) if isinstance(value, BaseModel) else value


class WorkflowResponseGuard:
    def __init__(self, *, ranked_candidates, top_k: int):
        if type(top_k) is not int or not 1 <= top_k <= 20:
            raise ValueError('GUARD_INVALID_TOP_K')
        self.top_k = top_k
        self._references = {}
        self._evidence_invalid = False
        try:
            if not isinstance(ranked_candidates, (list, tuple)) or len(ranked_candidates) > 2000:
                raise ValueError('CANDIDATE_EVIDENCE_INVALID')
            for product in ranked_candidates:
                reference = _reference(product)
                if reference.product_id in self._references:
                    raise ValueError('CANDIDATE_EVIDENCE_INVALID')
                self._references[reference.product_id] = reference.price
        except (ValidationError, ValueError) as exc:
            self._evidence_invalid = True
            self._evidence_error = exc  # Retain cause internally; never log raw values.

    def validate(self, response: WorkflowResponse) -> ResponseGuardResult:
        violations = []
        def fail(code, field, pid=None):
            # IDs only, never raw text, prices, prompts, exception messages or history.
            pid = pid if isinstance(pid, str) and pid.strip() and len(pid) <= 64 else None
            if len(violations) < 128:
                violations.append(GuardViolation(code=code, field=field, product_id=pid))
        if self._evidence_invalid:
            fail('CANDIDATE_EVIDENCE_INVALID', 'products')
        if not isinstance(response, WorkflowResponse):
            fail('RESPONSE_SCHEMA_ERROR', 'response')
        else:
            products = getattr(response, 'products', None)
            states = getattr(response, 'inventory_status', None)
            marketing = getattr(response, 'marketing', None)
            if not isinstance(products, list) or not isinstance(states, dict) or not isinstance(marketing, list):
                fail('RESPONSE_SCHEMA_ERROR', 'response')
            else:
                if len(products) > self.top_k:
                    fail('RESULT_LIMIT_EXCEEDED', 'top_k')
                seen = set()
                for value in products:
                    product = _payload(value)
                    if not isinstance(product, dict):
                        fail('INVALID_PRODUCT_DATA', 'products'); continue
                    pid = product.get('product_id')
                    valid_id = isinstance(pid, str) and bool(pid.strip()) and len(pid) <= 64
                    if not valid_id:
                        fail('INVALID_PRODUCT_DATA', 'product_id'); continue
                    if pid in seen or pid not in self._references:
                        fail('PRODUCT_NOT_IN_CANDIDATE', 'product_id', pid)
                    seen.add(pid)
                    for field in ('name', 'category'):
                        if not isinstance(product.get(field), str) or not product[field].strip():
                            fail('INVALID_PRODUCT_DATA', field, pid)
                    price = product.get('price')
                    finite = False
                    if type(price) in (int, float):
                        try:
                            finite = isfinite(price)
                        except OverflowError:
                            pass  # Unrepresentable numeric field, not a successful coercion.
                    if not finite or price < 0:
                        fail('INVALID_PRODUCT_DATA', 'price', pid)
                    elif pid in self._references and price != self._references[pid]:
                        fail('PRODUCT_PRICE_MISMATCH', 'price', pid)
                    state = _payload(states.get(pid))
                    if isinstance(state, dict) and state.get('status') == 'out_of_stock':
                        fail('OUT_OF_STOCK_PRODUCT', 'inventory_status', pid)
                for value in marketing:
                    copy = _payload(value)
                    text = copy.get('copy') if isinstance(copy, dict) else None
                    pid = copy.get('product_id') if isinstance(copy, dict) else None
                    if (not isinstance(text, str) or not text.strip()
                        or any(word in text for word in ('一定', '保证收益', '必然', '100%'))):
                        fail('INVALID_MARKETING_CONTENT', 'marketing', pid)
                if not violations:
                    try:
                        validated = WorkflowResponse.model_validate(response.model_dump(warnings=False))
                    except (ValidationError, PydanticSerializationError):
                        fail('RESPONSE_SCHEMA_ERROR', 'response')
        if violations:
            return ResponseGuardResult(success=False, error_code=violations[0].code, violations=violations)
        return ResponseGuardResult(success=True,
            validated_response=ValidatedWorkflowResponse(response=validated))
