# E-commerce Data Pipeline

Generate synthetic customers, products, and orders, then use PySpark to produce
business summaries from the generated data.

## Project structure

```text
genai-pyspark-pipeline/
├── data/
│   ├── processed/          # PySpark analytics output (CSV folders)
│   └── raw/                # Generated source CSV files
├── notebooks/              # Space for exploratory Jupyter notebooks
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_generator.py
│   └── spark_analytics.py
├── run_analytics.py
├── tests/
│   ├── test_data_generator.py
│   └── test_main.py
├── .gitignore
└── requirements.txt
```

## Requirements

- Python 3.10 or newer
- Java 17 or newer, available on `PATH` for PySpark

On Windows, install a JDK with
`winget install --id EclipseAdoptium.Temurin.17.JDK --exact`. Restart the
PowerShell or VS Code terminal afterward, then verify Java with `java -version`.
To refresh an already-open PowerShell session instead, run:

```powershell
$env:JAVA_HOME = [Environment]::GetEnvironmentVariable('JAVA_HOME', 'Machine')
$env:Path = "$env:JAVA_HOME\bin;$env:Path"
java -version
```

## Setup (PowerShell)

```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents environment activation, run commands using
`.\venv\Scripts\python.exe` instead.

## Run the pipeline

From the project root, generate the default-size Parquet datasets:

```powershell
python main.py
```

This writes `customers.parquet`, `products.parquet`, and `orders.parquet` to
`data/raw/` and reports the total elapsed time and each file size. Analyze those
files with Spark:

```powershell
python -m src.spark_analytics
```

This writes the results as Spark CSV output folders under `data/processed/`:
`top_customers`, `sales_by_category`, and `monthly_trends`. To display results
in the terminal and print timings for each operation, run:

```powershell
python run_analytics.py
```

Each analytics session uses local mode, 4 GB driver/executor memory, adaptive
query execution, and Kryo serialization. To generate the legacy CSV input files
instead, run `python -m src.data_generator`.

`SyntheticDataGenerator` returns pandas DataFrames and defaults to 100,000
customers, 10,000 products, and 1,000,000 orders. For example:

```python
from src.data_generator import SyntheticDataGenerator

datasets = SyntheticDataGenerator(seed=42).generate_all(
    n_customers=100,
    n_products=25,
    n_orders=500,
)
```

The class applies Pareto-weighted sampling with 80% of generated orders assigned
to 20% of customers. `SalesAnalytics` can also be used directly with an existing
`SparkSession` to load Parquet data and calculate customer, category, and
monthly sales results.

## Run tests

```powershell
python -m pytest
```

Generated data and Spark output are ignored by Git; the empty data folders are
retained with `.gitkeep` files.
