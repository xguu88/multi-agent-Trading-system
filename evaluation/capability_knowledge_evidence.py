"""Step13 A/B observations, not a collector or authority system."""
from typing import Literal
from pydantic import Field,model_validator
from models.capability_knowledge import KnowledgeModel,CapabilityKnowledgeEvidence
from models.workflow_capability_schema import RegistrySnapshot,Identifier,StepIdentifier


class KnowledgeRAGCase(KnowledgeModel):
    case_id: Identifier
    expected_document_ids: tuple[Identifier,...] = Field(max_length=10)
    expected_capabilities: tuple[Identifier,...] = Field(max_length=10)
    expected_status: Literal['accepted','clarification','rejected']
    snapshot: RegistrySnapshot
    intent_hash: str = Field(pattern=r'^[a-f0-9]{64}$')

    @model_validator(mode='after')
    def unique_gold(self):
        if any(len(v)!=len(set(v)) for v in (self.expected_document_ids,self.expected_capabilities)):
            raise ValueError('KNOWLEDGE_DUPLICATE_GOLD')
        return self


class KnowledgeRAGEvidence(KnowledgeModel):
    case_id: Identifier
    source: Literal['BEFORE','AFTER']
    provenance: Literal['synthetic_test','recorded_llm','static_retrieval']
    registry_version: Identifier
    manifest_hash: str = Field(pattern=r'^[a-f0-9]{64}$')
    intent_hash: str = Field(pattern=r'^[a-f0-9]{64}$')
    knowledge_version: str | None = Field(default=None,pattern=r'^[a-f0-9]{64}$')
    retrieved: tuple[CapabilityKnowledgeEvidence,...] | None = Field(default=None,max_length=10)
    selected_capabilities: tuple[Identifier,...] | None = Field(default=None,max_length=20)
    guard_pass: bool | None = None
    status: Literal['accepted','clarification','rejected','failure'] | None = None
    error_code: StepIdentifier | None = None

    @model_validator(mode='after')
    def coherent(self):
        if self.retrieved is not None and self.knowledge_version is None:
            raise ValueError('KNOWLEDGE_SOURCE_VERSION_REQUIRED')
        if self.retrieved is not None:
            if len({e.document_id for e in self.retrieved})!=len(self.retrieved):
                raise ValueError('KNOWLEDGE_DUPLICATE_DOCUMENT')
            if tuple(e.rank for e in self.retrieved)!=tuple(range(1,len(self.retrieved)+1)):
                raise ValueError('KNOWLEDGE_RANK_INVALID')
        if self.guard_pass is not None and self.selected_capabilities is None:
            raise ValueError('KNOWLEDGE_GUARD_WITHOUT_PLAN')
        if self.status=='accepted' and (self.guard_pass is not True or self.error_code is not None):
            raise ValueError('KNOWLEDGE_ACCEPTED_WITHOUT_GUARD')
        if self.status in {'rejected','failure'} and self.error_code is None:
            raise ValueError('KNOWLEDGE_FAILURE_CODE_REQUIRED')
        return self
