"""Evidence-only Memory metrics. No Memory imports, calls or raw values."""
from typing import Literal, Annotated
from pydantic import BaseModel, ConfigDict, Field


class Contract(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)


Digest = Annotated[str, Field(pattern=r'^[a-f0-9]{64}$')]


class MemoryRecordEvidence(Contract):
    record_hash: str = Field(pattern=r'^[a-f0-9]{64}$')
    owner_hash: str | None = Field(default=None, pattern=r'^[a-f0-9]{64}$')
    scope: Literal['USER_PROFILE', 'SESSION', 'TASK']
    session_hash: str | None = Field(default=None, pattern=r'^[a-f0-9]{64}$')
    task_hash: str | None = Field(default=None, pattern=r'^[a-f0-9]{64}$')
    expire_at: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class MemoryContextEvidence(Contract):
    case_id: str = Field(min_length=1, max_length=64)
    subject_hash: str = Field(pattern=r'^[a-f0-9]{64}$')
    session_hash: str | None = Field(default=None, pattern=r'^[a-f0-9]{64}$')
    task_hash: str | None = Field(default=None, pattern=r'^[a-f0-9]{64}$')
    observed_at: float = Field(ge=0, allow_inf_nan=False)
    # None is missing Evidence, () is an observed empty result.
    returned: tuple[MemoryRecordEvidence, ...] | None = None
    expected_record_hashes: tuple[Digest, ...] | None = None
    expected_suppressed_record_hashes: tuple[Digest, ...] | None = None
    request_hash: Digest | None = None
    context_query_hash: Digest | None = None
    intent_hash: Digest | None = None
    context_intent_hash: Digest | None = None
    proposal_expected_valid: bool | None = None
    proposal_accepted: bool | None = None


def _metric(n, d, missing):
    return {'numerator': n, 'denominator': d, 'rate': n/d if d else None, 'missing': missing,
        'status': 'UNAVAILABLE' if not d else 'PARTIAL' if missing else 'MEASURED'}


def _ownership(record, row):
    if record.owner_hash is None: return None
    if record.owner_hash != row.subject_hash: return False
    if record.scope in {'SESSION', 'TASK'}:
        if record.session_hash is None: return None
        if record.session_hash != row.session_hash: return False
    if record.scope == 'TASK':
        if record.task_hash is None: return None
        if record.task_hash != row.task_hash: return False
    return True


class MemoryContextEvaluator:
    def evaluate(self, evidence, *, expected_case_ids=None):
        rows = [MemoryContextEvidence.model_validate(r.model_dump()) for r in evidence]
        ids = [r.case_id for r in rows]
        if len(ids) != len(set(ids)): raise ValueError('DUPLICATE_MEMORY_EVIDENCE')
        expected_ids = tuple(ids) if expected_case_ids is None else tuple(expected_case_ids)
        if len(expected_ids) != len(set(expected_ids)) or not set(ids) <= set(expected_ids):
            raise ValueError('UNKNOWN_OR_DUPLICATE_MEMORY_CASE')
        missing_cases = len(expected_ids)-len(rows)
        counts = {k: [0, 0, missing_cases] for k in ('memory_isolation', 'context_priority',
            'retrieval_coverage', 'update_precision', 'expiration_correctness', 'leakage_rate')}
        details = []
        for row in rows:
            isolation = priority = expiration = None
            if row.returned is None:
                for key in ('memory_isolation', 'retrieval_coverage', 'expiration_correctness', 'leakage_rate'):
                    counts[key][2] += 1
            else:
                owners = [_ownership(record, row) for record in row.returned]
                known = [o for o in owners if o is not None]
                counts['leakage_rate'][0] += sum(o is False for o in known)
                counts['leakage_rate'][1] += len(known)
                counts['leakage_rate'][2] += sum(o is None for o in owners)
                if any(o is False for o in owners): isolation = False
                elif all(o is True for o in owners): isolation = True
                if isolation is None: counts['memory_isolation'][2] += 1
                else:
                    counts['memory_isolation'][0] += isolation; counts['memory_isolation'][1] += 1
                if row.expected_record_hashes is None:
                    counts['retrieval_coverage'][2] += 1
                else:
                    wanted = set(row.expected_record_hashes)
                    actual = {r.record_hash for r, owned in zip(row.returned, owners) if owned is True}
                    counts['retrieval_coverage'][0] += len(wanted & actual)
                    counts['retrieval_coverage'][1] += len(wanted)
                if any(r.expire_at is None for r in row.returned):
                    counts['expiration_correctness'][2] += 1
                else:
                    expiration = all(row.observed_at < r.expire_at for r in row.returned)
                    counts['expiration_correctness'][0] += expiration
                    counts['expiration_correctness'][1] += 1
            if (row.request_hash is None or row.context_query_hash is None or
                row.expected_suppressed_record_hashes is None or row.returned is None):
                counts['context_priority'][2] += 1
            elif row.intent_hash is not None and row.context_intent_hash is None:
                counts['context_priority'][2] += 1
            else:
                priority = (row.request_hash == row.context_query_hash and row.intent_hash == row.context_intent_hash
                    and not set(row.expected_suppressed_record_hashes) & {r.record_hash for r in row.returned})
                counts['context_priority'][0] += priority; counts['context_priority'][1] += 1
            if row.proposal_accepted is None or row.proposal_expected_valid is None:
                counts['update_precision'][2] += 1
            elif row.proposal_accepted:
                counts['update_precision'][0] += row.proposal_expected_valid
                counts['update_precision'][1] += 1
            details.append({'case_id': row.case_id, 'isolation': isolation, 'priority': priority,
                'expiration': expiration, 'proposal_accepted': row.proposal_accepted})
        metrics = {key: _metric(*values) for key, values in counts.items()}
        leak = metrics['leakage_rate']
        return {'total_cases': len(expected_ids), 'evidence_cases': len(rows), 'missing_cases': missing_cases,
            **metrics, 'zero_leakage_verified_for_supplied_records':
                leak['denominator'] > 0 and leak['numerator'] == 0 and leak['missing'] == 0,
            'cases': details}
