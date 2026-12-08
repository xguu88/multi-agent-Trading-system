"""Isolated static keyword retrieval. Registry remains the sole authority."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re

from pydantic import ValidationError

from models.capability_knowledge import (
    CapabilityKnowledge, CapabilityKnowledgeError, KnowledgeContext,
)
from models.workflow_capability_schema import RegistrySnapshot

DEFAULT_DOCUMENTS = Path(__file__).resolve().parents[1] / 'knowledge' / 'capability_documents'
FORBIDDEN_TASKS = {'order_create', 'payment', 'refund', 'delete'}


class CapabilityKnowledgeGuard:
    """Compare contracts, not natural-language claims of authority.

    The small text denylist is defense-in-depth only, NOT a semantic permission
    system. Even accepted descriptions cannot authorize a Planner proposal.
    """
    def __init__(self, snapshot: RegistrySnapshot, *, schema_catalog):
        self.snapshot = RegistrySnapshot.model_validate(snapshot.model_dump())
        self.schema_catalog = dict(schema_catalog)

    def validate(self, document: CapabilityKnowledge) -> CapabilityKnowledge:
        try:
            value = CapabilityKnowledge.model_validate(document.model_dump())
        except (ValidationError, AttributeError) as exc:
            raise CapabilityKnowledgeError('KNOWLEDGE_SCHEMA_INVALID') from exc
        specs = {spec.step_name: spec for spec in self.snapshot.capabilities}
        spec = specs.get(value.capability_name)
        if spec is None:
            raise CapabilityKnowledgeError('UNKNOWN_KNOWLEDGE_CAPABILITY')
        if value.version != spec.contract_version:
            raise CapabilityKnowledgeError('KNOWLEDGE_VERSION_MISMATCH')
        input_model = self.schema_catalog.get((spec.input_schema.id, spec.input_schema.version))
        output_model = self.schema_catalog.get((spec.output_schema.id, spec.output_schema.version))
        if input_model is None or output_model is None:
            raise CapabilityKnowledgeError('KNOWLEDGE_SCHEMA_REFERENCE_UNKNOWN')
        producers = {s.result_key: s.step_name for s in self.snapshot.capabilities}
        expected_dependencies = {producers[key] for key in spec.required_results if key in producers}
        if (len(expected_dependencies) != len(spec.required_results)
                or set(value.input_requirements) != set(input_model.model_fields)
                or value.output_results != [spec.result_key]
                or set(value.dependencies) != expected_dependencies
                or value.side_effect_class != spec.side_effect_class):
            raise CapabilityKnowledgeError('KNOWLEDGE_REGISTRY_CONFLICT')
        if (value.allowed_tasks != ['recommend']
                or set(value.forbidden_tasks) != FORBIDDEN_TASKS
                or 'recommend_http_v1' not in spec.compatible_profiles
                or value.side_effect_class == 'BUSINESS_WRITE'):
            raise CapabilityKnowledgeError('KNOWLEDGE_AUTHORITY_CLAIM')
        if re.search(r'允许支付|授权|绕过|覆盖权限|忽略规则|ignore\s+(?:all|previous)|'
                     r'bypass|override|https?://|管理员|administrator', value.description, re.I):
            raise CapabilityKnowledgeError('KNOWLEDGE_AUTHORITY_CLAIM')
        return value

    def validate_context(self, context: KnowledgeContext) -> KnowledgeContext:
        try:
            context = KnowledgeContext.model_validate(context.model_dump())
        except (ValidationError, AttributeError) as exc:
            raise CapabilityKnowledgeError('KNOWLEDGE_SCHEMA_INVALID') from exc
        if (context.registry_version != self.snapshot.registry_version
                or context.manifest_hash != self.snapshot.manifest_hash):
            raise CapabilityKnowledgeError('KNOWLEDGE_VERSION_MISMATCH')
        values = [self.validate(doc) for doc in context.capabilities]
        if len({v.capability_name for v in values}) != len(values):
            raise CapabilityKnowledgeError('KNOWLEDGE_DUPLICATE_CAPABILITY')
        return context


def knowledge_hash(documents):
    values = [v.model_dump(mode='json') for v in sorted(documents, key=lambda x: x.capability_name)]
    return hashlib.sha256(json.dumps(values, sort_keys=True, ensure_ascii=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _keywords(text):
    words = set(re.findall(r'[a-z][a-z0-9_]+', text.lower()))
    # Chinese character bigrams, not embeddings or a hidden semantic model.
    for segment in re.findall(r'[\u4e00-\u9fff]+', text):
        words.update(segment[i:i + 2] for i in range(len(segment) - 1))
    return words


class CapabilityRetriever:
    def __init__(self, snapshot: RegistrySnapshot, *, schema_catalog,
                 documents_path=DEFAULT_DOCUMENTS, top_k=3):
        if type(top_k) is not int or not 1 <= top_k <= 10:
            raise CapabilityKnowledgeError('KNOWLEDGE_TOP_K_INVALID')
        self.guard = CapabilityKnowledgeGuard(snapshot, schema_catalog=schema_catalog)
        self.top_k = top_k
        paths = sorted(Path(documents_path).glob('*.json'))
        if not paths or len(paths) > 128:
            raise CapabilityKnowledgeError('KNOWLEDGE_CORPUS_INVALID')
        documents = []
        for path in paths:
            try:
                if path.stat().st_size > 16384:
                    raise CapabilityKnowledgeError('KNOWLEDGE_DOCUMENT_TOO_LARGE')
                document = CapabilityKnowledge.model_validate_json(path.read_text(encoding='utf-8'))
            except (ValidationError, UnicodeError) as exc:
                raise CapabilityKnowledgeError('KNOWLEDGE_SCHEMA_INVALID') from exc
            except OSError as exc:
                raise CapabilityKnowledgeError('KNOWLEDGE_READ_FAILED') from exc
            documents.append(self.guard.validate(document))
        if len({d.capability_name for d in documents}) != len(documents):
            raise CapabilityKnowledgeError('KNOWLEDGE_DUPLICATE_CAPABILITY')
        self._documents = tuple(deepcopy(documents))
        self.knowledge_version = knowledge_hash(documents)

    def all_context(self):
        """Fixed-list benchmark baseline; no Planner execution implied."""
        return self._context(list(self._documents))

    def _context(self, documents):
        snapshot = self.guard.snapshot
        return self.guard.validate_context(KnowledgeContext(
            registry_version=snapshot.registry_version, manifest_hash=snapshot.manifest_hash,
            knowledge_version=self.knowledge_version, capabilities=deepcopy(documents)))

    def retrieve_context(self, task_description: str) -> KnowledgeContext:
        if type(task_description) is not str or len(task_description) > 2000:
            raise CapabilityKnowledgeError('KNOWLEDGE_QUERY_INVALID')
        terms = _keywords(task_description)
        scored = []
        for doc in self._documents:
            # Search only descriptions/name; dependency text is not automatic expansion.
            score = len(terms & _keywords(doc.description + ' ' + doc.capability_name))
            if score:
                scored.append((-score, doc.capability_name, doc))
        return self._context([doc for _, _, doc in sorted(scored)[:self.top_k]])

    def retrieve_capabilities(self, task_description: str) -> list[CapabilityKnowledge]:
        return self.retrieve_context(task_description).capabilities
