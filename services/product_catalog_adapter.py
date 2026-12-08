"""Validated local fixture catalog, not official merchant data or inventory."""
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, ValidationInfo, field_validator
from models.query_intent_schema import ValidatedUserIntent


class CatalogProduct(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=128)
    category: Literal['手机','笔记本','耳机','平板','配件']
    brand: str = Field(min_length=1, max_length=128)
    price: float = Field(ge=0, allow_inf_nan=False)
    features: list[str] = Field(max_length=32)
    description: str = Field(min_length=1, max_length=2000)

    @field_validator('id','name','brand','description')
    @classmethod
    def nonblank(cls, value, info: ValidationInfo):
        if not value.strip(): raise ValueError('CATALOG_EMPTY_TEXT')
        if info.field_name == 'id' and value != value.strip():
            raise ValueError('CATALOG_ID_WHITESPACE')
        return value.strip()

    @field_validator('features')
    @classmethod
    def feature_terms(cls, values):
        if any(not v.strip() or len(v) > 128 for v in values):
            raise ValueError('CATALOG_INVALID_FEATURE')
        if len({v.strip().casefold() for v in values}) != len(values):
            raise ValueError('CATALOG_DUPLICATE_FEATURE')
        return [v.strip() for v in values]


class ProductCatalogError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


class ProductCatalogAdapter:
    def __init__(self, path: str | Path | None = None):
        path = Path(path) if path is not None else Path(__file__).resolve().parents[1] / 'data/products.json'
        try:
            if path.stat().st_size > 5_000_000:
                raise ProductCatalogError('CATALOG_FILE_TOO_LARGE')
            values = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, UnicodeError) as exc:
            raise ProductCatalogError('CATALOG_READ_FAILED') from exc
        except json.JSONDecodeError as exc:
            raise ProductCatalogError('CATALOG_INVALID_JSON') from exc
        if not isinstance(values, list) or len(values) > 2000:
            raise ProductCatalogError('CATALOG_INVALID_TOP_LEVEL')
        try:
            rows = [CatalogProduct.model_validate(value) for value in values]
        except ValidationError as exc:
            raise ProductCatalogError('CATALOG_INVALID_PRODUCT') from exc
        if len({p.id for p in rows}) != len(rows):
            raise ProductCatalogError('CATALOG_DUPLICATE_ID')
        # Immutable internal snapshot; callers get detached copies, not shared lists.
        self._rows = tuple(rows)
        self._by_id = {p.id:p for p in rows}

    def list_products(self) -> list[CatalogProduct]:
        return [p.model_copy(deep=True) for p in self._rows]

    def get_product(self, product_id: str) -> CatalogProduct | None:
        if not isinstance(product_id, str): raise ProductCatalogError('CATALOG_INVALID_ID')
        product = self._by_id.get(product_id)
        return product.model_copy(deep=True) if product is not None else None

    def search_products(self, intent: ValidatedUserIntent) -> list[CatalogProduct]:
        # One filter implementation only; this convenience entry never parses text.
        from services.product_retrieval_service import ProductRetrievalService
        return ProductRetrievalService(self).search_products(intent)
