"""Local JSON + BM25/keyword retrieval over capability descriptions only."""
from collections import Counter
from math import log
import hashlib
import json
from pathlib import Path
import re
from pydantic import TypeAdapter,ValidationError
from models.capability_knowledge import (CapabilityKnowledgeDocument,CapabilityKnowledgeEvidence,
    CapabilityKnowledgeContext,CapabilityKnowledgeError,capability_document_hash)
from models.planner_schema import validate_intent
from services.capability_knowledge_guard import CapabilityKnowledgeGuard
from services.planner_client import planner_intent_hash

DEFAULT_KNOWLEDGE=Path(__file__).resolve().parents[1]/'knowledge/capability_documents_step13.json'


def _tokens(text):
    terms=re.findall(r'[a-z0-9_]+',text.casefold())
    for segment in re.findall(r'[\u4e00-\u9fff]+',text):
        terms.extend(segment[i:i+2] for i in range(len(segment)-1))
        if len(segment)==1: terms.append(segment)
    return terms


def _document_text(doc):
    return ' '.join((doc.capability,doc.description,doc.failure_behavior,*doc.task_tags,
                     *doc.input_requirements,*doc.output_provides,*doc.dependencies))


def _intent_terms(intent):
    # Confirmed fields only. No raw/effective_query, history, profile or Memory.
    intent=validate_intent(intent)
    return intent,set(_tokens(' '.join(('recommend',*intent.categories,*intent.positive_features,
        *intent.brands,*(('travel',) if intent.occasion=='旅行' else ())))))


class CapabilityKnowledgeStore:
    def __init__(self,snapshot,*,documents_path=DEFAULT_KNOWLEDGE,schema_catalog=None):
        self.guard=CapabilityKnowledgeGuard(snapshot,schema_catalog=schema_catalog)
        path=Path(documents_path)
        try:
            if path.stat().st_size>262144: raise CapabilityKnowledgeError('KNOWLEDGE_CORPUS_TOO_LARGE')
            docs=TypeAdapter(tuple[CapabilityKnowledgeDocument,...]).validate_json(path.read_text(encoding='utf-8'))
        except (ValidationError,UnicodeError) as exc:
            raise CapabilityKnowledgeError('KNOWLEDGE_SCHEMA_INVALID') from exc
        except OSError as exc: raise CapabilityKnowledgeError('KNOWLEDGE_READ_FAILED') from exc
        if not 1<=len(docs)<=128: raise CapabilityKnowledgeError('KNOWLEDGE_CORPUS_INVALID')
        self._documents=tuple(self.guard.validate_document(d) for d in docs)
        if len({d.id for d in docs})!=len(docs) or len({d.capability for d in docs})!=len(docs):
            raise CapabilityKnowledgeError('KNOWLEDGE_DUPLICATE_DOCUMENT')
        payload=[d.model_dump(mode='json') for d in sorted(docs,key=lambda d:d.id)]
        self.knowledge_version=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':'),
            ensure_ascii=True,allow_nan=False).encode()).hexdigest()
        self._counts=tuple(Counter(_tokens(_document_text(d))) for d in docs)
        self._lengths=tuple(sum(c.values()) for c in self._counts)
        self._average=sum(self._lengths)/len(docs)
        self._frequency=Counter(term for c in self._counts for term in c)

    def search_capability_knowledge(self,intent,top_k=3):
        if type(top_k) is not int or not 1<=top_k<=10: raise CapabilityKnowledgeError('KNOWLEDGE_TOP_K_INVALID')
        try: checked,terms=_intent_terms(intent)
        except (ValidationError,ValueError) as exc: raise CapabilityKnowledgeError('KNOWLEDGE_INTENT_INVALID') from exc
        if checked.needs_clarification: return ()
        scored=[]
        for doc,counts,length in zip(self._documents,self._counts,self._lengths):
            bm25=0.0
            for term in sorted(terms):
                tf=counts.get(term,0)
                if tf:
                    df=self._frequency[term]
                    bm25+=log(1+(len(self._documents)-df+.5)/(df+.5))*tf*2.5/(tf+1.5*(.25+.75*length/self._average))
            keyword=len(terms & set(counts))/len(terms) if terms else 0.0
            if bm25 or keyword: scored.append((doc,bm25,keyword))
        maximum=max((b for _,b,_ in scored),default=0.0)
        hits=sorted(((.7*b/maximum+.3*k if maximum else .3*k,d,b,k) for d,b,k in scored),
                    key=lambda v:(-v[0],v[1].id))[:top_k]
        return tuple(CapabilityKnowledgeEvidence(document_id=d.id,capability=d.capability,
            source_version=d.source_version,document_sha256=capability_document_hash(d),rank=i,
            matched_reason=tuple(v for v,score in [('BM25',b),('KEYWORD',k)] if score>0),
            bm25_score=b,keyword_score=k,hybrid_score=score) for i,(score,d,b,k) in enumerate(hits,1))

    def retrieve_context(self,intent,top_k=3):
        evidence=self.search_capability_knowledge(intent,top_k)
        docs={d.id:d for d in self._documents}
        try:
            context=CapabilityKnowledgeContext(registry_version=self.guard.snapshot.registry_version,
                manifest_hash=self.guard.snapshot.manifest_hash,knowledge_version=self.knowledge_version,
                intent_hash=planner_intent_hash(intent),documents=tuple(docs[e.document_id] for e in evidence),evidence=evidence)
        except ValidationError as exc: raise CapabilityKnowledgeError('KNOWLEDGE_CONTEXT_INVALID') from exc
        return self.guard.validate_context(context,intent)
