"""Bounded descriptive knowledge; never an executable capability or authority."""
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from models.workflow_capability_schema import Identifier, StepIdentifier, Version

Term = Annotated[str, Field(min_length=1, max_length=64)]
Task = Literal['recommend', 'order_create', 'payment', 'refund', 'delete']


class KnowledgeModel(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True,
                              revalidate_instances='always')


class CapabilityKnowledge(KnowledgeModel):
    capability_name: StepIdentifier
    description: str = Field(min_length=1, max_length=512)
    input_requirements: list[Identifier] = Field(max_length=16)
    output_results: list[Identifier] = Field(min_length=1, max_length=16)
    dependencies: list[StepIdentifier] = Field(max_length=16)
    side_effect_class: Literal['PURE', 'READ_ONLY', 'EXTERNAL_INFERENCE', 'BUSINESS_WRITE']
    allowed_tasks: list[Task] = Field(min_length=1, max_length=5)
    forbidden_tasks: list[Task] = Field(min_length=1, max_length=5)
    version: Version

    @model_validator(mode='after')
    def unique_terms(self):
        for key in ('input_requirements', 'output_results', 'dependencies',
                    'allowed_tasks', 'forbidden_tasks'):
            values = getattr(self, key)
            if len(values) != len(set(values)):
                raise ValueError('KNOWLEDGE_DUPLICATE_TERM')
        if set(self.allowed_tasks) & set(self.forbidden_tasks):
            raise ValueError('KNOWLEDGE_TASK_CONFLICT')
        return self


class KnowledgeContext(KnowledgeModel):
    registry_version: Identifier
    manifest_hash: str = Field(pattern=r'^[a-f0-9]{64}$')
    knowledge_version: str = Field(pattern=r'^[a-f0-9]{64}$')
    capabilities: list[CapabilityKnowledge] = Field(max_length=10)


class KnowledgeProvider(Protocol):
    """Trusted injected implementation; descriptions themselves remain data."""
    def retrieve_context(self, task_description: str) -> KnowledgeContext: ...


class CapabilityKnowledgeError(ValueError):
    def __init__(self, code: str):
        self.code = self.error_code = self.cause_code = code
        self.stage = 'KNOWLEDGE'
        super().__init__(code)


# Step13 contracts coexist with the legacy uppercase KnowledgeProvider schema.
class CapabilityKnowledgeDocument(KnowledgeModel):
    id: Identifier
    capability: Identifier
    description: str = Field(min_length=1, max_length=512, pattern=r'\S')
    input_requirements: tuple[Identifier, ...] = Field(max_length=16)
    output_provides: tuple[Identifier, ...] = Field(min_length=1, max_length=16)
    # Result keys, not capability names: matches Registry.required_results.
    dependencies: tuple[Identifier, ...] = Field(max_length=16)
    failure_behavior: str = Field(min_length=1, max_length=512, pattern=r'\S')
    forbidden_usage: tuple[Identifier, ...] = Field(max_length=16)
    source_version: Identifier
    contract_version: Version
    task_tags: tuple[Identifier, ...] = Field(default=(), max_length=16)

    @model_validator(mode='after')
    def unique_fields(self):
        for field in ('input_requirements','output_provides','dependencies','forbidden_usage','task_tags'):
            values = getattr(self,field)
            if len(values)!=len(set(values)): raise ValueError('KNOWLEDGE_DUPLICATE_TERM')
        return self


def capability_document_hash(document):
    import hashlib
    import json
    return hashlib.sha256(json.dumps(document.model_dump(mode='json'),sort_keys=True,
        separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()).hexdigest()


class CapabilityKnowledgeEvidence(KnowledgeModel):
    document_id: Identifier
    capability: Identifier
    matched_reason: tuple[Literal['BM25','KEYWORD'], ...] = Field(min_length=1,max_length=2)
    source_version: Identifier
    document_sha256: str = Field(pattern=r'^[a-f0-9]{64}$')
    rank: int = Field(ge=1,le=10)
    bm25_score: float = Field(ge=0,allow_inf_nan=False)
    keyword_score: float = Field(ge=0,le=1,allow_inf_nan=False)
    hybrid_score: float = Field(gt=0,le=1,allow_inf_nan=False)


class CapabilityKnowledgeContext(KnowledgeModel):
    registry_version: Identifier
    manifest_hash: str = Field(pattern=r'^[a-f0-9]{64}$')
    knowledge_version: str = Field(pattern=r'^[a-f0-9]{64}$')
    intent_hash: str = Field(pattern=r'^[a-f0-9]{64}$')
    documents: tuple[CapabilityKnowledgeDocument, ...] = Field(max_length=10)
    evidence: tuple[CapabilityKnowledgeEvidence, ...] = Field(max_length=10)

    @model_validator(mode='after')
    def linked(self):
        import json
        if len(self.documents)!=len(self.evidence): raise ValueError('KNOWLEDGE_EVIDENCE_MISMATCH')
        if len({d.id for d in self.documents})!=len(self.documents) or len({d.capability for d in self.documents})!=len(self.documents):
            raise ValueError('KNOWLEDGE_DUPLICATE_DOCUMENT')
        for rank,(doc,ev) in enumerate(zip(self.documents,self.evidence),1):
            if (doc.id,doc.capability,doc.source_version,capability_document_hash(doc),rank) != (
                ev.document_id,ev.capability,ev.source_version,ev.document_sha256,ev.rank):
                raise ValueError('KNOWLEDGE_EVIDENCE_MISMATCH')
        if len(json.dumps(self.model_dump(mode='json'),ensure_ascii=False))>16000:
            raise ValueError('KNOWLEDGE_CONTEXT_TOO_LARGE')
        return self
