import json
from pathlib import Path

import pytest

from services.product_catalog_adapter import ProductCatalogAdapter, ProductCatalogError


def write_catalog(tmp_path, values):
    path = tmp_path / 'products.json'
    path.write_text(json.dumps(values,ensure_ascii=False),encoding='utf-8')
    return path


def row(**updates):
    value = dict(id='phone001',name='Synthetic phone',category='手机',brand='小米',
                 price=3999,features=['拍照','旅行'],description='Synthetic fixture only')
    value.update(updates)
    return value


def test_default_catalog_size_and_categories():
    catalog = ProductCatalogAdapter()
    products = catalog.list_products()
    assert len(products) == 60 and len({p.id for p in products}) == 60
    assert {p.category for p in products} == {'手机','笔记本','耳机','平板','配件'}
    assert all('模拟商品' in p.description for p in products)


def test_get_product_and_detached_copy(tmp_path):
    catalog = ProductCatalogAdapter(write_catalog(tmp_path,[row()]))
    product = catalog.get_product('phone001')
    assert product.price == 3999 and catalog.get_product('missing') is None
    product.features.append('private mutation')
    assert catalog.get_product('phone001').features == ['拍照','旅行']
    catalog.list_products()[0].features.clear()
    assert catalog.list_products()[0].features


def test_empty_json_array_is_valid(tmp_path):
    assert ProductCatalogAdapter(write_catalog(tmp_path,[])).list_products() == []


def test_empty_file_is_not_silent_empty_catalog(tmp_path):
    path = tmp_path / 'empty.json'
    path.write_text('',encoding='utf-8')
    with pytest.raises(ProductCatalogError) as caught: ProductCatalogAdapter(path)
    assert caught.value.code == 'CATALOG_INVALID_JSON'


def test_missing_field(tmp_path):
    value = row()
    del value['brand']
    with pytest.raises(ProductCatalogError) as caught:
        ProductCatalogAdapter(write_catalog(tmp_path,[value]))
    assert caught.value.code == 'CATALOG_INVALID_PRODUCT'


def test_duplicate_id(tmp_path):
    with pytest.raises(ProductCatalogError) as caught:
        ProductCatalogAdapter(write_catalog(tmp_path,[row(),row(name='Another')]))
    assert caught.value.code == 'CATALOG_DUPLICATE_ID'


@pytest.mark.parametrize('updates', [{'price':-1},{'price':'3999'},{'features':'拍照'},
    {'features':['拍照',123]},{'features':['拍照','拍照']},{'id':''},{'name':' '},
    {'stock':100}, {'id':'phone001 '}])
def test_invalid_product_contract(tmp_path, updates):
    with pytest.raises(ProductCatalogError):
        ProductCatalogAdapter(write_catalog(tmp_path,[row(**updates)]))


def test_wrong_top_level(tmp_path):
    with pytest.raises(ProductCatalogError) as caught:
        ProductCatalogAdapter(write_catalog(tmp_path,{'products':[row()]}))
    assert caught.value.code == 'CATALOG_INVALID_TOP_LEVEL'


def test_missing_file(tmp_path):
    with pytest.raises(ProductCatalogError) as caught: ProductCatalogAdapter(tmp_path / 'missing.json')
    assert caught.value.code == 'CATALOG_READ_FAILED'
