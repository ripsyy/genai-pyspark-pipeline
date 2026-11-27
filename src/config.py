"""Project paths and default settings."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

DEFAULT_CUSTOMER_COUNT = 100
DEFAULT_PRODUCT_COUNT = 25
DEFAULT_ORDER_COUNT = 500
DEFAULT_RANDOM_SEED = 42

CUSTOMERS_FILENAME = "customers.csv"
PRODUCTS_FILENAME = "products.csv"
ORDERS_FILENAME = "orders.csv"
