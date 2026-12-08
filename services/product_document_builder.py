"""Only static, source-backed product facts belong in the embedding text."""
from models.schemas import Product


class ProductDocumentBuilder:
    @staticmethod
    def build(product: Product) -> tuple[str, dict]:
        text = "\n".join([
            f"商品名称：{product.name}", f"品牌：{product.brand}",
            f"类目：{product.category}", f"标签：{'、'.join(product.tags)}",
            f"描述：{product.description}",
        ])
        return text, {"product_id": product.product_id, "category": product.category,
                      "brand": product.brand, "price": float(product.price)}
