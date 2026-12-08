from typing import Protocol
from pydantic import ValidationError
from models.workflow_response import WorkflowResponse
from evaluation.framework.evaluation_report import binary_section,ratio


class LLMJudge(Protocol):
    def evaluate(self,response,reference):
        """Optional external interface only. Never instantiated or called here."""
        ...


class ResponseEvaluator:
    def evaluate(self,cases,evidence):
        def check(c,e):
            if c.expected_status!='success': return {}
            values={'response_schema_validity':None,'product_consistency':None,'price_consistency':None,
                    'response_guard_pass':e.response_guard_pass if e else None}
            if e is None or e.response is None: return values
            try:
                response=WorkflowResponse.model_validate(e.response.model_dump())
            except ValidationError:
                values['response_schema_validity']=False
                return values
            values['response_schema_validity']=True
            if e.candidate_prices is not None:
                ids=[p.product_id for p in response.products]
                values['product_consistency']=len(set(ids))==len(ids) and set(ids)<=set(e.candidate_prices)
                values['price_consistency']=all(e.candidate_prices.get(p.product_id)==p.price for p in response.products)
            return values
        output=binary_section(cases,evidence,check)
        for name in ('relevance','correctness','completeness','helpfulness'):
            output.metrics[name]=ratio([None for c in cases if c.expected_status=='success'])
        return output  # No paid judge; structural correctness is not semantic quality.
