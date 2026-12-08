import asyncio
import numpy as np
from models.schemas import Product
from services.product_document_builder import ProductDocumentBuilder
from services.product_vector_service import ProductVectorService


class Encoder:
    def encode(self, texts, **kwargs):
        return np.array([[1., 0.] if '耳机' in t else [0., 1.] for t in texts])


def test_document_excludes_dynamic_fields():
    p = Product(product_id='SECRET_ID', name='耳机', category='耳机', price=1234, stock=9876)
    text, metadata = ProductDocumentBuilder.build(p)
    assert all(value not in text for value in ['SECRET_ID', '1234', '9876'])
    assert metadata['price'] == 1234
    assert 'stock' not in metadata


def test_persistent_index_upsert_search_delete_rebuild(tmp_path):
    async def run():
        service = ProductVectorService(path=tmp_path, encoder=Encoder())
        p = Product(product_id='A', name='耳机', category='耳机', price=12)
        assert await service.build_index([p]) == 1
        assert await service.upsert_products([p.model_copy(update={'price': 20})]) == 1
        result = await service.semantic_search('耳机')
        assert result['hits'][0]['product_id'] == 'A'
        assert result['hits'][0]['metadata']['price'] == 20
        assert (await service.health_check())['count'] == 1
        await service.delete_product('A')
        assert (await service.health_check())['count'] == 0
        assert await service.rebuild_index([p]) == 1
    asyncio.run(run())
