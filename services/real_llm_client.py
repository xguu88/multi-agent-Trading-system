"""One attempt OpenAI-compatible transport; no business logic or output repair."""
import json
import asyncio
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from time import perf_counter
import httpx
from services.llm_client import LLMClient, LLMAPIError, LLMJSONError


class RealLLMTransportError(LLMAPIError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


@dataclass
class CallBudget:
    """Single sequential benchmark run, shared by BOTH Intent and Planner."""
    max_calls: int
    max_estimated_cost: float
    calls: int = 0
    reserved_cost: float = 0.0

    def __post_init__(self):
        if (type(self.max_calls) is not int or self.max_calls < 1 or
                type(self.max_estimated_cost) not in (int,float) or
                not math.isfinite(self.max_estimated_cost) or self.max_estimated_cost < 0):
            raise ValueError('LLM_BUDGET_INVALID')

    def reserve(self, config):
        if config.input_price is None or config.output_price is None:
            raise RealLLMTransportError('LLM_PRICING_REQUIRED')
        worst = (config.max_input_tokens*config.input_price + config.max_output_tokens*config.output_price)/1e6
        if self.calls >= self.max_calls or self.reserved_cost + worst > self.max_estimated_cost:
            raise RealLLMTransportError('LLM_BUDGET_EXHAUSTED')
        self.calls += 1
        self.reserved_cost += worst


class RealLLMClient(LLMClient):
    def __init__(self, config, *, budget, transport=None):
        self.config, self.budget, self.transport = config, budget, transport
        self.call_count = 0
        self.observations = []
        self.preflight_error = None

    async def generate_json(self, system_prompt: str, user_prompt: str) -> dict:
        # Conservative byte bound (not a claimed tokenizer). Prevent unlimited input.
        if len((system_prompt+user_prompt).encode('utf-8')) + 256 > self.config.max_input_tokens:
            self.preflight_error = 'LLM_INPUT_BUDGET_EXCEEDED'
            raise RealLLMTransportError('LLM_INPUT_BUDGET_EXCEEDED')
        try: self.budget.reserve(self.config)
        except RealLLMTransportError as exc:
            self.preflight_error = exc.code
            raise
        self.call_count += 1
        start = perf_counter()
        row = {'timestamp':datetime.now(timezone.utc).isoformat(), 'json_valid':None,
               'input_tokens':None,'output_tokens':None,'total_tokens':None,'estimated_cost':None,'error':None,
               'response_model':None}
        headers = {'Content-Type':'application/json'}
        if self.config.api_key is not None:
            headers['Authorization'] = 'Bearer '+self.config.api_key.get_secret_value()
        body = {'model':self.config.model, 'temperature':self.config.temperature,
                'max_tokens':self.config.max_output_tokens, 'response_format':{'type':'json_object'},
                'messages':[{'role':'system','content':system_prompt},{'role':'user','content':user_prompt}]}
        if self.config.provider=='deepseek' and self.config.thinking is not None:
            body['thinking']={'type':self.config.thinking}
        try:
            async with asyncio.timeout(self.config.timeout), httpx.AsyncClient(transport=self.transport, timeout=self.config.timeout,
                                        trust_env=False, follow_redirects=False) as client:
                async with client.stream('POST',self.config.base_url.rstrip('/')+'/chat/completions',
                                         headers=headers,json=body) as response:
                    if response.status_code < 200 or response.status_code >= 300:
                        raise RealLLMTransportError('LLM_HTTP_ERROR')
                    chunks=[];size=0
                    async for chunk in response.aiter_bytes():
                        size += len(chunk)
                        if size > 1048576: raise RealLLMTransportError('LLM_RESPONSE_TOO_LARGE')
                        chunks.append(chunk)
            try:
                envelope=json.loads(b''.join(chunks))
                actual_model=envelope.get('model')
                if isinstance(actual_model,str) and 0<len(actual_model)<=200: row['response_model']=actual_model
                usage=envelope.get('usage') or {}
                for field,key in [('input_tokens','prompt_tokens'),('output_tokens','completion_tokens'),('total_tokens','total_tokens')]:
                    value=usage.get(key)
                    row[field]=value if type(value) is int and value>=0 else None
                if row['input_tokens'] is not None and row['output_tokens'] is not None:
                    row['estimated_cost']=(row['input_tokens']*self.config.input_price+row['output_tokens']*self.config.output_price)/1e6
                choice=envelope['choices'][0]
                if choice.get('finish_reason') not in {'stop',None}:
                    raise RealLLMTransportError('LLM_INCOMPLETE_OUTPUT')
                content=choice['message']['content']
                if not isinstance(content,str): raise TypeError()
            except (KeyError, IndexError, TypeError, AttributeError, json.JSONDecodeError) as exc:
                raise RealLLMTransportError('LLM_PROTOCOL_ERROR') from exc
            try: result=json.loads(content)
            except json.JSONDecodeError as exc:
                row['json_valid']=False
                raise LLMJSONError('LLM_JSON_ERROR') from exc
            row['json_valid']=True
            return result  # Schema belongs to the UNCHANGED Agent, not transport.
        except (httpx.TimeoutException, TimeoutError) as exc:
            row['error']='LLM_TIMEOUT'
            raise TimeoutError('LLM_TIMEOUT') from exc
        except httpx.TransportError as exc:
            row['error']='LLM_TRANSPORT_ERROR'
            raise RealLLMTransportError('LLM_TRANSPORT_ERROR') from exc
        except (LLMJSONError, RealLLMTransportError) as exc:
            row['error']=getattr(exc,'code','LLM_JSON_ERROR')
            raise
        finally:
            row['latency_ms']=(perf_counter()-start)*1000
            self.observations.append(row)
