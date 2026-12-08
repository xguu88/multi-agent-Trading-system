"""Offline exact-label metrics; no parsing, retrieval, ranking or runtime calls."""
from statistics import mean

HARD=('categories','price_min','price_max','brands','excluded_brands','positive_features','negative_features','occasion')


def metric(n,d,*,eligible,missing=0):
    return {'numerator':n,'denominator':d,'rate':n/d if d else None,'eligible':eligible,'missing_evidence':missing}


def facts(value):
    if value is None:return set()
    result=set()
    for key in HARD:
        v=getattr(value,key)
        if isinstance(v,tuple):result.update((key,s.casefold()) for s in v)
        elif v is not None:result.add((key,v))
    return result


def equal(a,b):
    return {v.casefold() for v in a}=={v.casefold() for v in b} if isinstance(a,tuple) and isinstance(b,tuple) else a==b


def product_checks(p,c):
    checks=[];tags={t.casefold() for t in p.tags}
    if c.categories:checks.append(p.category in c.categories)
    if c.price_min is not None:checks.append(p.price>=c.price_min)
    if c.price_max is not None:checks.append(p.price<=c.price_max)
    if c.brands:checks.append(p.brand.casefold() in {v.casefold() for v in c.brands})
    if c.excluded_brands:checks.append(p.brand.casefold() not in {v.casefold() for v in c.excluded_brands})
    if c.positive_features:checks.append({v.casefold() for v in c.positive_features}<=tags)
    if c.negative_features:checks.append(not ({v.casefold() for v in c.negative_features}&tags))
    if c.occasion:checks.append(c.occasion.casefold() in tags)
    return checks


def latency(values):
    ordered=sorted(values)
    def percentile(p):
        if not ordered:return None
        at=(len(ordered)-1)*p;lo=int(at);hi=min(lo+1,len(ordered)-1)
        return ordered[lo]+(ordered[hi]-ordered[lo])*(at-lo)
    return {'samples':len(values),'mean':mean(values) if values else None,'p50':percentile(.5),'p95':percentile(.95),'unit':'ms'}
