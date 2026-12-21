# Data dictionary

The source is the UCI Online Retail II workbook. The loader concatenates workbook sheets; cleaning and validation are performed before modelling. Confirm exact raw types and schema against the downloaded source workbook because source releases may differ.

## Transaction-level fields

| Field | Meaning in the pipeline | Notes |
|---|---|---|
| `Invoice` | Invoice identifier | Distinct invoice count is used for purchase frequency. |
| `StockCode` | Product identifier | Used for product diversity and affinity. |
| `Description` | Product description | May be missing or inconsistent in source data. |
| `Quantity` | Units on an invoice line | Non-positive quantities are audited and excluded from positive-sales modelling. |
| `InvoiceDate` | Transaction timestamp | Parsed as datetime; used for temporal cutoffs. |
| `Price` | Source unit price | Not assumed to represent a verified common currency. |
| `Customer ID` | Customer identifier | Missing IDs remain in transaction-level EDA but are excluded from customer-level modelling. |
| `Country` | Source country label | Used for market slicing and within-country monetary percentile. |
| `LineRevenue` | Derived line value | Source quantity multiplied by source price after cleaning; remains in unverified source units. |

## Customer feature snapshot

| Feature | Definition |
|---|---|
| `recency_days` | Days from latest historical purchase to the snapshot cutoff. |
| `frequency_invoices` | Number of distinct historical invoices. |
| `monetary_revenue` | Historical sum of line revenue; excluded from model inputs. |
| `quantity_sum` | Historical units. |
| `unique_products` | Number of distinct stock codes purchased. |
| `customer_age_days` | Days from first observed purchase to cutoff. |
| `avg_order_value` | Historical monetary revenue divided by distinct invoice count; excluded from model inputs. |
| `avg_units_per_invoice` | Historical units divided by distinct invoice count. |
| `purchase_rate_per_30d` | Historical invoice frequency scaled by customer age. |
| `median_interpurchase_days` | Median gap between distinct historical purchase dates. |
| `std_interpurchase_days` | Standard deviation of gaps between distinct historical purchase dates. |
| `avg_invoice_lines` | Mean number of transaction lines per historical invoice. |
| `avg_distinct_products_per_invoice` | Mean distinct products per historical invoice. |
| `max_invoice_lines` | Maximum transaction-line count in a historical invoice. |
| `weekend_purchase_share` | Share of historical transaction rows on weekends. |
| `active_months` | Number of calendar months with historical activity. |
| `monetary_percentile_country` | Within-country percentile rank of historical monetary revenue. |
| `future_invoices` | Distinct invoices during the next 90 days; target-support field, excluded from model inputs. |
| `future_revenue` | Future revenue during the next 90 days; excluded from model inputs. |
| `repeat_purchase_90d` | Binary target: at least one future invoice in the 90-day horizon. |
| `cutoff_date` | Feature snapshot cutoff; excluded from model inputs. |
| `horizon_end` | End of the 90-day target horizon; excluded from model inputs. |

## Data handling

Returns, cancellations, non-positive quantity/price and invalid dates are audited by the cleaning pipeline. Inspect `data/interim/quality_audit.json` after each run for actual row counts and rates. This document describes field semantics; it does not substitute for the run-specific quality audit.
