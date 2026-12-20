"""SmartShop AI — trust-aware, review-driven shopping assistant engine.

The package is deliberately free of external services: catalog data lives in
``data/products.json`` and ``data/reviews.json`` and every recommendation,
trust score and chat reply is computed locally from that data.
"""

__all__ = ["__version__"]
__version__ = "1.0.0"
