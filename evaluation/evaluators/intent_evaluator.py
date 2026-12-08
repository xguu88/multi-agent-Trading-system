from evaluation.framework.evaluation_report import binary_section,ratio,Metric
from evaluation.metrics.classification import facts,f_scores


class IntentEvaluator:
    def evaluate(self,cases,evidence):
        def check(c,e):
            values={}
            if c.expected_intent is not None:
                expected=c.expected_intent.model_dump(exclude_unset=True)
                actual=e.intent.model_dump(exclude_unset=True) if e and e.intent else {}
                values['intent_accuracy']=all(k in actual and actual[k]==v for k,v in expected.items()) if e and e.intent else None
                keys={'categories','brands','excluded_brands','positive_features','negative_features','price_min','price_max'}
                values['entity_extraction_accuracy']=(all(k in actual and actual[k]==v for k,v in expected.items() if k in keys)
                    if e and e.intent and any(k in keys for k in expected) else None)
            if c.expected_status!='failure':
                predicted=e.intent.needs_clarification if e and e.intent and e.intent.needs_clarification is not None else (
                    e.status=='clarification' if e and e.status!='failure' else None)
                values['clarification_decision_accuracy']=(predicted==(c.expected_status=='clarification')
                    if predicted is not None else None)
            return values
        section=binary_section(cases,evidence,check)
        pairs=[]
        eligible=0
        confusion=dict(TP=0,TN=0,FP=0,FN=0)
        observed=0
        for c in cases:
            e=evidence.get(c.case_id)
            if c.expected_intent is not None:
                eligible+=1
                if e and e.intent:
                    expected=facts(c.expected_intent)
                    # Only fields explicitly annotated are scored; optional-null
                    # expectations exclude that field's asserted facts.
                    actual=facts(e.intent, c.expected_intent.model_fields_set)
                    pairs.append((expected,actual))
            if c.expected_status=='failure' or e is None: continue
            predicted=e.intent.needs_clarification if e.intent and e.intent.needs_clarification is not None else (
                e.status=='clarification' if e.status!='failure' else None)
            if predicted is None: continue
            observed+=1
            positive=c.expected_status=='clarification'
            confusion['TP' if positive and predicted else 'FN' if positive else 'FP' if predicted else 'TN']+=1
        section.metrics.update(f_scores(pairs,eligible))
        for key,count in confusion.items():
            section.metrics[key]=Metric(numerator=float(count),denominator=observed,rate=count/observed if observed else None,
                eligible=sum(c.expected_status!='failure' for c in cases),
                missing_evidence=sum(c.expected_status!='failure' for c in cases)-observed,
                status='UNAVAILABLE' if not observed else 'PARTIAL' if observed<sum(c.expected_status!='failure' for c in cases) else 'MEASURED')
        return section
