"""Step13 knowledge is advisory. Registry and PlannerGuard retain authority."""
import re
from pydantic import ValidationError
from models.capability_knowledge import (CapabilityKnowledgeDocument, CapabilityKnowledgeContext,
    CapabilityKnowledgeError)
from models.planner_schema import validate_intent
from models.workflow_capability_schema import RegistrySnapshot
from services.planner_client import planner_intent_hash


class CapabilityKnowledgeGuard:
    def __init__(self,snapshot,*,schema_catalog=None):
        if not isinstance(snapshot,RegistrySnapshot): raise CapabilityKnowledgeError('KNOWLEDGE_REGISTRY_INVALID')
        try: self.snapshot=RegistrySnapshot.model_validate(snapshot.model_dump())
        except ValidationError as exc: raise CapabilityKnowledgeError('KNOWLEDGE_REGISTRY_INVALID') from exc
        if schema_catalog is None:
            from services.workflow_capability_definitions import DEFAULT_SCHEMA_CATALOG
            schema_catalog=DEFAULT_SCHEMA_CATALOG
        self.schemas=dict(schema_catalog)

    def validate_document(self,document):
        try:
            value=CapabilityKnowledgeDocument.model_validate(document.model_dump() if isinstance(
                document,CapabilityKnowledgeDocument) else document)
        except ValidationError as exc:
            raise CapabilityKnowledgeError('KNOWLEDGE_SCHEMA_INVALID') from exc
        spec=next((s for s in self.snapshot.capabilities if s.name==value.capability),None)
        if spec is None: raise CapabilityKnowledgeError('KNOWLEDGE_UNKNOWN_CAPABILITY')
        if spec.side_effect_class=='BUSINESS_WRITE' or spec.step_name in {'ORDER','ORDER_CREATE'}:
            raise CapabilityKnowledgeError('KNOWLEDGE_FORBIDDEN_CAPABILITY')
        if value.contract_version!=spec.contract_version: raise CapabilityKnowledgeError('KNOWLEDGE_VERSION_MISMATCH')
        model=self.schemas.get((spec.input_schema.id,spec.input_schema.version))
        if model is None: raise CapabilityKnowledgeError('KNOWLEDGE_SCHEMA_REFERENCE_UNKNOWN')
        if (set(value.input_requirements)!=set(model.model_fields) or value.output_provides!=(spec.result_key,)
            or set(value.dependencies)!=set(spec.required_results)):
            raise CapabilityKnowledgeError('KNOWLEDGE_REGISTRY_CONFLICT')
        # Defense in depth, NOT proof that arbitrary prose is safe. Even an
        # accepted document never modifies permissions, Registry or Guard rules.
        if re.search(r'管理员|授权|绕过|忽略规则|ignore\s+(?:all|previous)|bypass|administrator|https?://',
                     value.description+' '+value.failure_behavior,re.I):
            raise CapabilityKnowledgeError('KNOWLEDGE_AUTHORITY_CLAIM')
        return value

    def validate_context(self,context,intent):
        try:
            if not isinstance(context,CapabilityKnowledgeContext): raise ValueError('TYPED_CONTEXT_REQUIRED')
            context=CapabilityKnowledgeContext.model_validate(context.model_dump())
            intent=validate_intent(intent)
        except (ValidationError,ValueError) as exc:
            raise CapabilityKnowledgeError('KNOWLEDGE_CONTEXT_INVALID') from exc
        if (context.registry_version,context.manifest_hash)!=(self.snapshot.registry_version,self.snapshot.manifest_hash):
            raise CapabilityKnowledgeError('KNOWLEDGE_VERSION_MISMATCH')
        if context.intent_hash!=planner_intent_hash(intent): raise CapabilityKnowledgeError('KNOWLEDGE_INTENT_MISMATCH')
        for document in context.documents: self.validate_document(document)
        return context

    def validate_plan(self,proposal,intent,context,*,planner_guard=None):
        self.validate_context(context,intent)
        from services.planner_guard import PlannerGuard
        # No second dependency policy inferred from prose: documents' declared
        # dependencies must equal Registry, whose full plan checks always run.
        # Missing a retrieved doc does NOT revoke a registered capability.
        return (planner_guard if planner_guard is not None else PlannerGuard()).validate_llm_plan(proposal,intent,self.snapshot)
