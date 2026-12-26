"""Multi-format dataset ingestion (Pandas, Polars, DuckDB) and enterprise sample dataset builder."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import polars as pl

from core.config.settings import get_settings
from core.exceptions.errors import ValidationError


def load_dataframe(dataset_path: str | Path, prefer_polars: bool = True) -> pd.DataFrame:
    """Load CSV, Parquet, JSON, or Excel datasets cleanly into a Pandas DataFrame."""
    path = Path(dataset_path)
    if not path.exists():
        raise ValidationError(f"Dataset file not found: '{dataset_path}'")

    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            if prefer_polars:
                return pl.read_csv(path, ignore_errors=True).to_pandas()
            return pd.read_csv(path)
        if suffix in (".parquet", ".pq"):
            return pl.read_parquet(path).to_pandas() if prefer_polars else pd.read_parquet(path)
        if suffix == ".json":
            return pd.read_json(path)
        if suffix == ".jsonl":
            return pd.read_json(path, lines=True)
        if suffix in (".xlsx", ".xls"):
            return pd.read_excel(path)
        raise ValidationError(f"Unsupported dataset file format: '{suffix}'")
    except ValidationError:
        raise
    except Exception:
        # Fallback to pandas for irregular CSV encodings
        if suffix == ".csv":
            return pd.read_csv(path)
        raise


def duckdb_dataset_summary(dataset_path: str | Path) -> dict[str, Any]:
    """Run fast DuckDB analytical metadata summary over CSV/Parquet files."""
    path = Path(dataset_path)
    if path.suffix.lower() not in (".csv", ".parquet", ".pq"):
        df = load_dataframe(path)
        return {"engine": "pandas", "row_count": len(df), "column_count": len(df.columns)}

    con = duckdb.connect(":memory:")
    try:
        if path.suffix.lower() == ".csv":
            rel = con.read_csv(str(path))
        else:
            rel = con.read_parquet(str(path))
        row_count = rel.count("*").fetchall()[0][0]
        columns = list(rel.columns)
        return {
            "engine": "duckdb",
            "row_count": int(row_count),
            "column_count": len(columns),
            "columns": columns,
        }
    finally:
        con.close()


def dataset_fingerprint(dataset_path: str | Path) -> str:
    h = hashlib.sha256()
    with open(dataset_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_sample_datasets(samples_dir: Path | None = None) -> dict[str, str]:
    """Generate realistic enterprise tabular datasets (Churn, House Prices, Time-Series, Pure Noise)."""
    out_dir = samples_dir or (get_settings().data_dir / "samples")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    paths: dict[str, str] = {}

    # 1. Customer Churn (Binary Classification with imbalance, missingness, categoricals, numeric signal)
    churn_path = out_dir / "customer_churn.csv"
    if not churn_path.exists():
        n = 600
        tenure = rng.integers(1, 72, size=n)
        monthly_charges = rng.normal(72, 24, size=n).clip(18, 145)
        support_tickets = rng.poisson(1.8, size=n)
        contract = rng.choice(["month_to_month", "one_year", "two_year"], size=n, p=[0.55, 0.25, 0.20])
        payment = rng.choice(["electronic_check", "credit_card", "bank_transfer"], size=n, p=[0.45, 0.30, 0.25])
        usage_gb = rng.gamma(4.0, 8.0, size=n)
        total_charges = (tenure * monthly_charges + rng.normal(0, 45, size=n)).clip(20)
        logit = (
            -1.4
            - 0.045 * tenure
            + 0.028 * monthly_charges
            + 0.48 * support_tickets
            + np.where(contract == "month_to_month", 1.15, np.where(contract == "one_year", -0.35, -1.1))
            + np.where(payment == "electronic_check", 0.55, -0.2)
            - 0.012 * usage_gb
        )
        prob = 1.0 / (1.0 + np.exp(-logit))
        churn = (rng.random(n) < prob).astype(int)
        df_churn = pd.DataFrame(
            {
                "customer_id": [f"CUST-{10000 + i}" for i in range(n)],
                "tenure_months": tenure.astype(float),
                "monthly_charges": np.round(monthly_charges, 2),
                "total_charges": np.round(total_charges, 2),
                "support_tickets": support_tickets,
                "contract_type": contract,
                "payment_method": payment,
                "monthly_usage_gb": np.round(usage_gb, 2),
                "churn": churn,
            }
        )
        # Inject realistic 3% missing values
        miss_idx = rng.choice(n, size=18, replace=False)
        df_churn.loc[miss_idx[:9], "total_charges"] = np.nan
        df_churn.loc[miss_idx[9:], "payment_method"] = None
        df_churn.to_csv(churn_path, index=False)
    paths["customer_churn"] = str(churn_path.resolve())

    # 2. Housing Valuation (Regression)
    housing_path = out_dir / "house_prices.csv"
    if not housing_path.exists():
        n = 500
        sqft = rng.normal(1950, 550, size=n).clip(650, 4600)
        bedrooms = rng.integers(1, 6, size=n)
        bathrooms = (bedrooms * 0.65 + rng.normal(0.4, 0.3, size=n)).clip(1.0, 5.0).round(1)
        age_years = rng.integers(0, 65, size=n)
        neighborhood = rng.choice(["downtown", "suburb_north", "suburb_south", "waterfront"], size=n)
        neigh_premium = np.select(
            [neighborhood == "waterfront", neighborhood == "downtown", neighborhood == "suburb_north"],
            [140000, 75000, 35000],
            default=0,
        )
        price = (
            65000
            + 185 * sqft
            + 18000 * bedrooms
            + 22000 * bathrooms
            - 1200 * age_years
            + neigh_premium
            + rng.normal(0, 18000, size=n)
        ).clip(85000)
        df_house = pd.DataFrame(
            {
                "sqft": np.round(sqft, 1),
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "age_years": age_years,
                "neighborhood": neighborhood,
                "lot_size_acres": np.round(rng.uniform(0.08, 1.4, size=n), 3),
                "sale_price": np.round(price, 2),
            }
        )
        df_house.to_csv(housing_path, index=False)
    paths["house_prices"] = str(housing_path.resolve())

    # 3. Pure Random Noise Dataset (verifies Information Sufficiency Gate rejects meaningless data)
    noise_path = out_dir / "pure_noise.csv"
    if not noise_path.exists():
        n = 200
        df_noise = pd.DataFrame(
            {
                "f1": rng.normal(0, 1, size=n),
                "f2": rng.normal(0, 1, size=n),
                "f3": rng.uniform(0, 100, size=n),
                "cat1": rng.choice(["A", "B", "C"], size=n),
                "target": rng.integers(0, 2, size=n),
            }
        )
        df_noise.to_csv(noise_path, index=False)
    paths["pure_noise"] = str(noise_path.resolve())

    # 4. Daily Sales Forecasting (Time Series)
    ts_path = out_dir / "daily_sales_forecast.csv"
    if not ts_path.exists():
        n = 240
        dates = pd.date_range("2025-01-01", periods=n, freq="D")
        t = np.arange(n)
        weekly = 25 * np.sin(2 * np.pi * t / 7.0)
        trend = 120 + 0.35 * t
        promo = (rng.random(n) < 0.15).astype(int)
        sales = (trend + weekly + 35 * promo + rng.normal(0, 6.0, size=n)).clip(20)
        df_ts = pd.DataFrame(
            {
                "date": dates.strftime("%Y-%m-%d"),
                "promo_active": promo,
                "avg_temp_c": np.round(18 + 10 * np.sin(2 * np.pi * t / 365.0) + rng.normal(0, 2, size=n), 1),
                "daily_sales": np.round(sales, 2),
            }
        )
        df_ts.to_csv(ts_path, index=False)
    paths["daily_sales_forecast"] = str(ts_path.resolve())

    return paths
