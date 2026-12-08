"""Bounded, rule-only parser. No catalog/Agent imports, I/O, memory or LLM."""
from __future__ import annotations

import re

from models.query_intent_schema import (
    ClarificationResult, NaturalLanguageRequest, ValidatedUserIntent,
)
from services.query_normalizer import QueryNormalizer

# Explicit local vocabulary, not a claim to query the authoritative catalog.
CATEGORIES = {
    '手机': ('手机', '智能手机'), '耳机': ('耳机',), '平板': ('平板',),
    '笔记本': ('笔记本', '电脑'), '显示器': ('显示器',),
    '存储': ('存储', 'SSD', '固态硬盘', '移动硬盘', '硬盘'),
    '配件': ('配件', '充电器'), '穿戴': ('穿戴', '手表'),
    '无人机': ('无人机',), '游戏机': ('游戏机',),
}
BRANDS = {name: (name,) for name in (
    'Apple', '华为', '小米', 'vivo', 'OPPO', '三星', 'Sony', 'Anker',
    '机械革命', 'Dell', '罗技', '绿联', '大疆', 'Nintendo',
)}
FEATURES = {'拍照': ('拍照', '摄影', '影像', '人像', '长焦', '航拍'),
            '学生': ('学生党',), '学习': ('学习',), '办公': ('办公',)}
OCCASIONS = {'旅行': ('旅行', '旅游', '出游')}
NEGATIVE = ('不要', '不想要', '不考虑', '排除', '拒绝', '不选')
MARKERS = re.compile('|'.join(sorted((*NEGATIVE, '只要', '只考虑', '但要', '想要', '要', '推荐'), key=len, reverse=True)))
NUMBER = r'\d+(?:\.\d+)?'
QUESTIONS = {
    'unsupported_bundle_budget': '当前仅支持单商品预算；请按一个品类分别说明预算，可以吗？',
    'price_conflict': '价格下限高于上限，请确认单商品价格范围。',
    'brand_conflict': '同一品牌同时被要求和排除，请确认需要哪些品牌。',
    'feature_conflict': '同一特征同时被要求和排除，请确认该特征的偏好。',
    'unknown_category': '请明确要推荐的支持品类，例如手机、耳机或存储。',
    'unsupported_price': '请用人民币数字说明单商品预算，例如3000到5000元。',
    'ambiguous_price': '出现多组预算条件，请确认一个单商品价格范围。',
    'ambiguous_negation': '否定条件的范围不明确，请直接说明要或不要的品牌。',
    'unresolved_negation': '未能可靠识别排除对象，请明确不要的品牌或特征。',
    'unsupported_category_exclusion': '暂不支持排除品类，请直接列出希望推荐的品类。',
    'unrecognized_requirement': '部分需求暂无法可靠解析，请分别说明品类、品牌和单商品预算。',
}


def _mentions(text, vocabulary):
    hits = []
    for canonical, aliases in vocabulary.items():
        for alias in aliases:
            escaped = re.escape(alias)
            if alias.isascii():
                escaped = r'(?<![A-Za-z0-9])' + escaped + r'(?![A-Za-z0-9])'
            hits.extend((m.start(), m.end(), canonical)
                        for m in re.finditer(escaped, text, re.IGNORECASE))
    # Prefer the longest alias at the same position, eliminate overlapping aliases.
    selected = []
    for hit in sorted(hits, key=lambda h: (h[0], -(h[1] - h[0]))):
        if not selected or hit[0] >= selected[-1][1]:
            selected.append(hit)
    return selected


def _polarity(text, start):
    prefix = re.split(r'[,，。;；!?！？]', text[:start])[-1]
    markers = list(MARKERS.finditer(prefix))
    return bool(markers and markers[-1].group() in NEGATIVE)


class QueryParser:
    """parse(message) is stateless; clarification is a ValidatedUserIntent subtype."""
    def __init__(self, normalizer=None):
        self.normalizer=normalizer if normalizer is not None else QueryNormalizer(
            category_aliases=CATEGORIES,brand_terms=tuple(BRANDS))
        self.feature_vocabulary=dict(FEATURES)
        for term,aliases in self.normalizer.feature_vocabulary.items():
            self.feature_vocabulary[term]=tuple(dict.fromkeys(
                (*self.feature_vocabulary.get(term,()),*aliases)))

    @staticmethod
    def _clarify(message, reason):
        return ClarificationResult(raw_query=message, effective_query=message,
            confidence=0.0, source='RULE', reason=reason,
            clarification_question=QUESTIONS[reason])

    def parse(self, message: str) -> ValidatedUserIntent:
        normalized=self.normalizer.normalize(message)
        if normalized.ambiguous_property_budget:
            return self._clarify(normalized.raw_query,'unrecognized_requirement')
        return self._parse_standard(normalized.standard_query,normalized.raw_query)

    def _parse_standard(self, message: str, raw_query: str) -> ValidatedUserIntent:
        clarify = lambda reason: self._clarify(raw_query, reason)
        # Bundle totals and per-category quotas must never become per-item budgets.
        if re.search(r'总预算|总价|合计|一共|各\s*(?:一|1|两|2)|套餐', message):
            return clarify('unsupported_bundle_budget')
        if re.search(r'不是不要|并非不要|不一定|除非|不仅|除了|不要.*(?:不是|不想)', message):
            return clarify('ambiguous_negation')
        if re.search(r'预算\s*(?:改成|改为|改到)', message):
            return clarify('ambiguous_price')
        if re.search(r'(?:不要|排除|不考虑).*?(?:但是|但)(?!要|不要|只要|只考虑)', message):
            return clarify('ambiguous_negation')
        if re.search(r'美元|美金|欧元|港币|人民币以外|低于|小于|高于|大于|[<>≤≥]|(?:预算|价格)\s*[-+]\d|\d\s*(?:万|千|[kKwW])', message):
            return clarify('unsupported_price')

        categories = _mentions(message, CATEGORIES)
        brands = _mentions(message, BRANDS)
        features = _mentions(message, self.feature_vocabulary)
        occasions = _mentions(message, OCCASIONS)
        positive_brands = [name for start, _, name in brands if not _polarity(message, start)]
        excluded_brands = [name for start, _, name in brands if _polarity(message, start)]
        positive_features = [name for start, _, name in features if not _polarity(message, start)]
        # A specific exclusion must not broaden "不要长焦" to "不要拍照".
        negative_features = [
            name if message[start:end] in {'摄影', '拍照', '学生党', '学习', '办公',
                *(entry.parser_term for entry in self.normalizer.ontology.values())} else message[start:end]
            for start, end, name in features if _polarity(message, start)
        ]
        if set(positive_brands) & set(excluded_brands):
            return clarify('brand_conflict')
        if set(positive_features) & set(negative_features):
            return clarify('feature_conflict')
        # A negative marker must immediately govern a recognized object. Do not
        # let "不要Foo手机" drop Foo and turn into an unrestricted phone query.
        entities = sorted([*brands, *features, *categories])
        for marker in re.finditer('|'.join(sorted(NEGATIVE, key=len, reverse=True)), message):
            tail = message[marker.end():]
            end = re.search(r'[,，。;；!?！？]', tail)
            limit = marker.end() + (end.start() if end else len(tail))
            following = [hit for hit in entities if marker.end() <= hit[0] < limit]
            if not following or message[marker.end():following[0][0]].strip():
                return clarify('unresolved_negation')
            if following[0] in categories:
                return clarify('unsupported_category_exclusion')
        for start, _, _ in categories:
            if _polarity(message, start) and re.search(r'(?:和|或|与|以及|、)\s*$', message[:start]):
                return clarify('unsupported_category_exclusion')
        if not categories:
            return clarify('unknown_category')

        minimums, maximums, price_spans = [], [], []
        # Explicit diagnostic policy: approximate budgets mean +/-10 percent,
        # not an exact cap. Multiple/compound budgets still fail closed below.
        approximate = rf'(?:大概\s*)?({NUMBER})\s*元?\s*(?:左右|附近)|大概\s*({NUMBER})\s*元?'
        for match in re.finditer(approximate, message):
            if re.match(r'\s*(?:以内|以下|以上|起步)', message[match.end():]):
                return clarify('ambiguous_price')
            amount = float(match[1] or match[2])
            minimums.append(amount * 0.9); maximums.append(amount * 1.1)
            price_spans.append(match.span())
        range_pattern = rf'({NUMBER})\s*(?:到|至|[-～~])\s*({NUMBER})\s*元?'
        for match in re.finditer(range_pattern, message):
            minimums.append(float(match[1])); maximums.append(float(match[2]))
            price_spans.append(match.span())
        patterns = (
            (rf'({NUMBER})\s*元?\s*(?:以内|以下|之内)', maximums),
            (rf'(?:不超过|最多|上限(?:为|是)?)\s*({NUMBER})\s*元?', maximums),
            (rf'({NUMBER})\s*元?\s*(?:以上|起步)', minimums),
            (rf'(?:不低于|至少|下限(?:为|是)?)\s*({NUMBER})\s*元?', minimums),
            (rf'预算\s*(?:是|为)?\s*({NUMBER})\s*元?', maximums),
        )
        for pattern, target in patterns:
            for match in re.finditer(pattern, message):
                # Bare budget prefix must not reinterpret the start of a range.
                if any(a <= match.start(1) < b for a, b in price_spans):
                    continue
                target.append(float(match[1]))
                price_spans.append(match.span())
        if len(set(minimums)) > 1 or len(set(maximums)) > 1:
            return clarify('ambiguous_price')
        minimum = minimums[0] if minimums else None
        maximum = maximums[0] if maximums else None
        if minimum is not None and maximum is not None and minimum > maximum:
            return clarify('price_conflict')
        if ('预算' in message or '价格' in message) and not price_spans:
            return clarify('unsupported_price')

        # Coverage check: supported objects, price expressions and small grammar
        # only. Unhandled text is not silently interpreted as an absent constraint.
        chars = list(message)
        for start, end in [*(hit[:2] for hit in [*categories, *brands, *features, *occasions]), *price_spans]:
            chars[start:end] = ' ' * (end - start)
        remainder = ''.join(chars)
        grammar = ('我想买', '帮我', '不想要', '不考虑', '只考虑', '不低于',
            '希望同时满足',
            '不超过', '人民币', '适合', '推荐', '不要', '排除', '拒绝', '不选',
            '只要', '想要', '但是', '但要', '或者', '以及', '预算', '价格',
            '以内', '以下', '之内', '以上', '最低', '最高', '上限', '下限',
            '一个', '一款', '商品', '产品', '最好', '更好', '偏好', '可以',
            '我', '请', '买', '想', '要', '的', '和', '或', '与', '及', '也', '但', '好', '为', '是', '元', '吗')
        remainder = re.sub('|'.join(sorted(grammar, key=len, reverse=True)), '', remainder)
        if re.sub(r'[\s,，。;；!?！？、/]', '', remainder):
            return clarify('unrecognized_requirement')
        # Floats may overflow on a 2000-digit numeric expression; fail closed.
        if any(value is not None and value == float('inf') for value in (minimum, maximum)):
            return clarify('unsupported_price')
        if len({name for _, _, name in occasions}) > 1:
            return clarify('unrecognized_requirement')
        return ValidatedUserIntent(raw_query=raw_query, effective_query=raw_query,
            categories=list(dict.fromkeys(name for _, _, name in categories)),
            brands=list(dict.fromkeys(positive_brands)),
            excluded_brands=list(dict.fromkeys(excluded_brands)),
            price_min=minimum, price_max=maximum,
            positive_features=list(dict.fromkeys(positive_features)),
            negative_features=list(dict.fromkeys(negative_features)),
            occasion=occasions[0][2] if occasions else None, confidence=1.0, source='RULE')
