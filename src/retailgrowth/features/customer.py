"""Customer features and future targets built at a strict temporal cutoff."""
from __future__ import annotations
import numpy as np
import pandas as pd

# Keep the exact same leakage/currency exclusions across every classifier benchmark.
MODEL_FEATURE_EXCLUSIONS = {
    "repeat_purchase_90d", "future_revenue", "future_invoices",
    "cutoff_date", "horizon_end", "Customer ID",
    "monetary_revenue", "avg_order_value",
}

def build_customer_snapshot(transactions: pd.DataFrame, cutoff: str | pd.Timestamp,
                            horizon_days: int = 90) -> pd.DataFrame:
    if horizon_days <= 0:
        raise ValueError("horizon_days must be positive.")
    cutoff_ts = pd.Timestamp(cutoff)
    horizon_end = cutoff_ts + pd.Timedelta(days=horizon_days)
    data = transactions.dropna(subset=["Customer ID"]).copy()
    if "Country" not in data:
        data["Country"] = "Unknown"
    history = data.loc[data.InvoiceDate <= cutoff_ts].copy()
    future = data.loc[data.InvoiceDate.gt(cutoff_ts) & data.InvoiceDate.le(horizon_end)].copy()
    if history.empty:
        raise ValueError("No customer history exists at the selected cutoff.")
    grouped = history.groupby("Customer ID", observed=True)
    features = grouped.agg(recency_days=("InvoiceDate", lambda x: (cutoff_ts-x.max()).days),
        frequency_invoices=("Invoice", "nunique"), monetary_revenue=("LineRevenue", "sum"),
        quantity_sum=("Quantity", "sum"), unique_products=("StockCode", "nunique"),
        first_purchase=("InvoiceDate", "min"),
        country=("Country", lambda x: x.mode().iloc[0] if not x.mode().empty else "Unknown"))
    features["customer_age_days"] = (cutoff_ts-features.pop("first_purchase")).dt.days.clip(lower=0)
    features["avg_order_value"] = features.monetary_revenue / features.frequency_invoices.clip(lower=1)
    features["avg_units_per_invoice"] = features.quantity_sum / features.frequency_invoices.clip(lower=1)
    features["purchase_rate_per_30d"] = features.frequency_invoices / (
        features.customer_age_days.clip(lower=30)/30)
    # Purchase cadence features are calculated from historical transactions only.
    occasions = history.drop_duplicates(["Customer ID", "InvoiceDate"]).sort_values("InvoiceDate")
    gaps = occasions.groupby("Customer ID", observed=True)["InvoiceDate"].diff().dt.total_seconds() / 86400
    cadence = gaps.groupby(occasions["Customer ID"]).agg(
        median_interpurchase_days="median", std_interpurchase_days="std"
    )
    features = features.join(cadence)
    features["median_interpurchase_days"] = features["median_interpurchase_days"].fillna(
        features["customer_age_days"].clip(lower=1)
    )
    features["std_interpurchase_days"] = features["std_interpurchase_days"].fillna(0)
    invoice_stats = history.groupby(["Customer ID", "Invoice"], observed=True).agg(
        invoice_lines=("StockCode", "size"),
        invoice_products=("StockCode", "nunique"),
        invoice_date=("InvoiceDate", "first"),
    )
    basket = invoice_stats.groupby(level=0).agg(
        avg_invoice_lines=("invoice_lines", "mean"),
        avg_distinct_products_per_invoice=("invoice_products", "mean"),
        max_invoice_lines=("invoice_lines", "max"),
    )
    features = features.join(basket)
    features["weekend_purchase_share"] = (
        history.assign(_weekend=history["InvoiceDate"].dt.dayofweek >= 5)
        .groupby("Customer ID", observed=True)["_weekend"].mean()
    )
    monthly_activity = history.assign(_month=history["InvoiceDate"].dt.to_period("M"))
    features["active_months"] = monthly_activity.groupby("Customer ID", observed=True)["_month"].nunique()
    features["monetary_percentile_country"] = features.groupby("country").monetary_revenue.rank(pct=True)
    labels = future.groupby("Customer ID", observed=True).agg(
        future_invoices=("Invoice", "nunique"), future_revenue=("LineRevenue", "sum"))
    features = features.join(labels, how="left")
    features[["future_invoices","future_revenue"]] = features[
        ["future_invoices","future_revenue"]].fillna(0)
    features["repeat_purchase_90d"] = (features.future_invoices > 0).astype("int8")
    features["cutoff_date"] = cutoff_ts
    features["horizon_end"] = horizon_end
    return features.replace([np.inf,-np.inf], np.nan).fillna(0).reset_index()
