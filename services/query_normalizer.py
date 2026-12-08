"""Finite text normalization only. Unknown clauses remain for Parser rejection.

No intent creation, prices arithmetic, recommendations, generation or services.
English ontology IDs are internal; existing Chinese tags stay compatible.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter
from models.query_intent_schema import NaturalLanguageRequest


AliasTerm=Annotated[str,Field(min_length=1,max_length=64)]
AliasList=Annotated[list[AliasTerm],Field(min_length=1,max_length=16)]


class FeatureAlias(BaseModel):
    model_config = ConfigDict(strict=True,extra='forbid',frozen=True)
    intent_term: str = Field(min_length=1,max_length=32)
    parser_term: str = Field(min_length=1,max_length=32)
    aliases: AliasList
    variants: dict[AliasTerm,AliasList]


@dataclass(frozen=True)
class NormalizedQuery:
    raw_query: str
    standard_query: str
    applied_rules: tuple[str,...]
    ambiguous_property_budget: bool = False


def _pattern(term):
    escaped=re.escape(term)
    return r'(?<![A-Za-z0-9])'+escaped+r'(?![A-Za-z0-9])' if term.isascii() else escaped


class QueryNormalizer:
    def __init__(self, *, category_aliases=None,brand_terms=(),ontology_path=None):
        path=Path(ontology_path) if ontology_path else Path(__file__).resolve().parents[1]/'data/query_feature_alias.json'
        if path.stat().st_size > 20000: raise ValueError('QUERY_ONTOLOGY_TOO_LARGE')
        self.ontology=TypeAdapter(dict[str,FeatureAlias]).validate_python(json.loads(path.read_text(encoding='utf-8')))
        if set(self.ontology)!={'camera','battery','lightweight','student','office','gaming','travel'}:
            raise ValueError('QUERY_ONTOLOGY_KEYS_INVALID')
        self.categories=category_aliases or {}
        self.brands=tuple(brand_terms)

    @property
    def feature_vocabulary(self):
        values={}
        for key,entry in self.ontology.items():
            if key=='travel': continue  # Existing occasion channel, not a new hard feature.
            values[entry.intent_term]=(entry.parser_term,)
            values.update({term:(term,) for term in entry.variants})
        return values

    def normalize(self, query: str) -> NormalizedQuery:
        raw=NaturalLanguageRequest(message=query).message
        text=raw
        applied=[]
        def replace(pattern,replacement,label):
            nonlocal text
            changed=re.sub(pattern,replacement,text,flags=re.IGNORECASE)
            if changed!=text:
                applied.append(label)
                text=changed
        # Longest-first single pass prevents cascade or alias substring changes.
        aliases={alias:entry.parser_term for entry in self.ontology.values() for alias in entry.aliases}
        for entry in self.ontology.values():
            aliases.update({alias:term for term,items in entry.variants.items() for alias in items})
        pattern='|'.join(_pattern(term) for term in sorted(aliases,key=len,reverse=True))
        folded={k.casefold():v for k,v in aliases.items()}
        replace(pattern,lambda m:folded[m.group().casefold()],'feature_alias')
        if self.categories:
            aliases={alias:canonical for canonical,items in self.categories.items() for alias in items}
            pattern='|'.join(_pattern(term) for term in sorted(aliases,key=len,reverse=True))
            folded={k.casefold():v for k,v in aliases.items()}
            replace(pattern,lambda m:folded[m.group().casefold()],'category_alias')
        number=r'\d+(?:\.\d+)?'
        def inclusive_max(match):
            prefix=re.split(r'[,，。;；!?！？]',text[:match.start()])[-1]
            # Do not turn a unitless battery/capacity limit into a price cap.
            if match['unit'] or re.search(r'预算|价格',prefix):
                return '不超过'+match['amount']+match['unit']
            return match.group()
        replace(rf'不能超过(?P<amount>{number})(?P<unit>元?)',inclusive_max,'budget_inclusive_max')
        replace(r'(?:希望)?预算(?:最好)?控制在', '预算','budget_prefix')
        replace(r'(?:我能接受的)?价格范围(?:是|在)?','价格','budget_range_prefix')
        replace(r'价格希望在','价格','budget_range_prefix')
        # Redundant reference to an already present explicit numeric range.
        # No numbers, bound words or new constraints are removed.
        if re.search(rf'{number}\s*(?:到|至|[-～~])\s*{number}',text):
            replace(r'不想超出这个预算区间[。]?','', 'budget_range_reference')
        # Request/category expression only, NOT arbitrary conversational trimming.
        replace(r'能帮我找一下','推荐','category_request')
        replace(r'(?:一台)?笔记本电脑','笔记本','category_expression')
        replace(r'(?:这次|请)(?=不要|不考虑|不选|排除)','', 'negation_prefix')
        replace(r'不想买|不想选择','不要','negation_marker')
        if self.brands:
            pattern='|'.join(_pattern(b) for b in sorted(self.brands,key=len,reverse=True))
            excluded=re.findall(r'(?:不要|不考虑|不选|排除)\s*('+pattern+r')',text,flags=re.IGNORECASE)
            mentioned=re.findall(pattern,text,flags=re.IGNORECASE)
            if len({b.casefold() for b in excluded})==1 and len({b.casefold() for b in mentioned})==1:
                replace(r'(?:请)?不要把这个品牌混进推荐列表','不要'+excluded[0],'negation_reference')
        # This fixed noun suffix changes no feature polarity or object.
        replace(r'拍照需求','拍照','feature_expression')
        # A numeric device property is not automatically a money constraint.
        # The existing Intent has no capacity/weight/duration fields; flag it,
        # do not remove units/numbers or fabricate an interpretation.
        ambiguous=bool(re.search(r'(?:续航|电池|轻薄|游戏性能|拍照)\s*'
            r'(?:不能超过|不超过|最多|至少)?\s*\d',text))
        return NormalizedQuery(raw,text,tuple(dict.fromkeys(applied)),ambiguous)
