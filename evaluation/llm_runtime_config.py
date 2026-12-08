"""Explicit evaluation-only configuration. Never loads a business .env file."""
import os
from typing import Literal
from urllib.parse import urlsplit
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator


class LLMRuntimeConfig(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    provider: Literal['openai_compatible', 'deepseek', 'local']
    base_url: str
    model: str = Field(min_length=1, max_length=200)
    api_key: SecretStr | None = Field(default=None, repr=False, exclude=True)
    temperature: float = Field(default=0.0, ge=0, le=2, allow_inf_nan=False)
    timeout: float = Field(default=10.0, gt=0, le=300, allow_inf_nan=False)
    max_output_tokens: int = Field(default=1024, ge=64, le=8192)
    max_input_tokens: int = Field(default=16384, ge=1024, le=1000000)
    # User supplied prices, per million tokens; no assumed current pricing.
    input_price: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    output_price: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    currency: Literal['USD','CNY'] = 'USD'
    thinking: Literal['disabled','enabled'] | None = None

    @model_validator(mode='after')
    def transport_boundary(self):
        url = urlsplit(self.base_url)
        if (not url.hostname or url.username or url.password or url.query or url.fragment
                or url.scheme not in {'https', 'http'}):
            raise ValueError('LLM_ENDPOINT_INVALID')
        if url.scheme == 'http' and (self.provider != 'local' or url.hostname not in {'localhost','127.0.0.1','::1'}):
            raise ValueError('LLM_TLS_REQUIRED')
        if self.provider != 'local' and (self.api_key is None or not self.api_key.get_secret_value().strip()):
            raise ValueError('LLM_CREDENTIAL_REQUIRED')
        if (self.input_price is None) != (self.output_price is None):
            raise ValueError('LLM_PRICE_PAIR_REQUIRED')
        return self

    @classmethod
    def from_env(cls, environ=None):
        env = os.environ if environ is None else environ
        def price(name):
            value = env.get(name)
            return None if value is None else float(value)
        return cls(provider=env['LLM_PROVIDER'], base_url=env['LLM_BASE_URL'],
            model=env['MODEL_NAME'], api_key=SecretStr(env['LLM_API_KEY']) if env.get('LLM_API_KEY') else None,
            temperature=float(env.get('TEMPERATURE','0')), timeout=float(env.get('TIMEOUT','10')),
            max_output_tokens=int(env.get('LLM_MAX_OUTPUT_TOKENS','1024')),
            max_input_tokens=int(env.get('LLM_MAX_INPUT_TOKENS','16384')),
            currency=env.get('LLM_PRICE_CURRENCY','USD'), thinking=env.get('LLM_THINKING'),
            input_price=price('LLM_INPUT_PRICE_PER_MILLION'), output_price=price('LLM_OUTPUT_PRICE_PER_MILLION'))

    def public_metadata(self):
        # Do not persist credentials, host names, URL path or connection options.
        return {k:getattr(self,k) for k in ('provider','model','temperature','timeout','max_output_tokens',
                                           'max_input_tokens','input_price','output_price','currency','thinking')}
