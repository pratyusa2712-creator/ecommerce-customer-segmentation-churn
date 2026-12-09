# E-commerce Customer Segmentation & Churn Prediction

Who are an online retailer's customers, and who is about to stop buying? This project segments **4,324 customers** of a UK online gift retailer by purchasing behaviour, and predicts **90-day churn** with a model validated on a later time period it never saw.

**🔗 Live app:** [ecommerce-customer-segmentation-churn-pratyusa.streamlit.app](https://ecommerce-customer-segmentation-churn-pratyusa.streamlit.app/)  ·  **Data:** [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) (541,909 transactions, Dec 2010 – Dec 2011)

![Churn rate by segment](reports/figures/segment_churn.png)

## Key results

| | |
|---|---|
| **Segments** | 4 behaviour-based segments whose 90-day churn ranges from **14% (Champions)** to **63% (Low-Value Small Basket)** |
| **Churn model** | Logistic Regression, **ROC-AUC 0.741 on an out-of-time test** (trained on June 2011, tested on September 2011) |
| **Targeting value** | The **20% riskiest customers churn at 66%** vs 43% overall: a **1.5× lift** for retention campaigns |
| **Recall** | Catches **72% of churners** at a 0.5 threshold (60% precision) |
| **Data quality** | Netted 7,454 cancellations against the original orders, removing **£486k of sales that never happened** |

## Business questions

1. **How should customers be grouped** so marketing can treat them differently?
2. **Which customers will make no purchase in the next 90 days**, and how much better than a simple rule can we find them?

## Approach

### 1. Data cleaning: [`01_data_cleaning.ipynb`](notebooks/01_data_cleaning.ipynb)
- Removed duplicates, rows without a customer, and non-product lines (postage, manual adjustments, fees, discounts, gift vouchers).
- **Cancellations netted against original purchases.** Dropping the `C` invoices alone still counts the cancelled order as a sale. For example, an 80,995-unit order cancelled 12 minutes later would otherwise be the #1 product by revenue. Each cancellation is matched to earlier purchases of the same product by the same customer.
- Result: 388,133 clean purchase lines, 18,268 orders, **£8.25M** revenue.

### 2. Exploratory analysis: [`02_eda.ipynb`](notebooks/02_eda.ipynb)

![Monthly revenue](reports/figures/monthly_revenue.png)

- **Strong Q4 seasonality:** September–November bring in 36% of annual revenue.
- **Growth comes from more customers, not more orders per customer.** Orders per active customer stay at 1.3–1.6 every month, and **35% of customers ordered only once**, so retention is the untapped lever.
- **Revenue is concentrated:** the top 20% of customers bring in 74% of revenue, and the UK accounts for 82%.

### 3. Customer segmentation: [`03_customer_segmentation.ipynb`](notebooks/03_customer_segmentation.ipynb)
- Features as of a snapshot date: Recency, Frequency, Monetary, average order value and items per order. Each is `log1p`-transformed (they are very skewed) and standardised.
- **K-Means, Agglomerative (Ward) and DBSCAN compared** on silhouette, Davies-Bouldin and Calinski-Harabasz. K-Means wins at every k. DBSCAN finds no usable structure: small `eps` values mark 13–62% of customers as noise, large ones put about 98% in one cluster, and the settings in between score below K-Means.
- **k = 4**: k = 2 only splits active from inactive customers. Silhouette is nearly flat from k = 4 to 6, and 4 is the smallest k on that plateau that gives clearly different, actionable groups. Segment names are **assigned by rules on the cluster profiles**, never hard-coded to cluster numbers.

| Segment | Customers | Profile | 90-day churn | Suggested action |
|---|---|---|---|---|
| **Champions** | 736 | ~9 orders, last order ~3 weeks ago, ~£4.3k spend | 14% | Loyalty rewards, referrals |
| **Big-Basket Occasional** | 573 | ~2.5 orders, ~£860 per order | 36% | Account-style outreach timed to their buying cycle |
| **Mid-Value At-Risk** | 1,333 | ~1.8 orders, ~£280 per order | 51% | Win-back offers before Q4: the largest group worth saving |
| **Low-Value Small Basket** | 721 | ~1.6 orders, ~£116 per order | 63% | Low-cost automated reactivation |

### 4. Churn prediction: [`04_churn_prediction.ipynb`](notebooks/04_churn_prediction.ipynb)

**Validation that mimics real use.** A random split mixes customers from the same moment in time, so this project tests on a later period instead:

| | Snapshot | Features from | Churn = no purchase between |
|---|---|---|---|
| Train | 13 Jun 2011 | purchases before 13 Jun | 13 Jun – 10 Sep 2011 |
| Test | 11 Sep 2011 | purchases before 11 Sep | 11 Sep – 9 Dec 2011 |

The model is chosen by 5-fold CV on the training snapshot only, and the test snapshot is used once.

| Model | CV ROC-AUC (train) | **Out-of-time ROC-AUC** | PR-AUC | Recall | Precision | Churn rate in top 20% |
|---|---|---|---|---|---|---|
| **Logistic Regression** (log + scaled) | **0.757** | **0.741** | **0.636** | 0.720 | **0.602** | **65.9%** |
| Random Forest | 0.739 | 0.731 | 0.602 | 0.789 | 0.579 | 64.4% |
| Gradient Boosting (hist.) | 0.710 | 0.713 | 0.589 | 0.795 | 0.563 | 62.5% |
| *Frequency-only baseline* | | 0.723 | | | | |
| *Recency-only baseline* | | 0.685 | | | | |

![Model evaluation](reports/figures/churn_model_evaluation.png)

**What the model learned.** Purchase frequency carries most of the signal: frequency alone reaches 0.723. The full model adds about 0.02. Six richer features (orders and spend in the last 90 days, distinct products, days between orders, recency relative to the customer's usual gap, orders per month) added less than 0.005, so the simpler model was kept. Bigger gains would likely need new data, such as browsing, returns or marketing contacts, rather than more transformations of the same transactions.

![Feature importance](reports/figures/feature_importance.png)

### 5. App: [`app.py`](app.py)
A Streamlit app that:
- **scores a new customer** from basic inputs (derived features are calculated, and impossible combinations are rejected),
- **lists all 4,324 customers** scored as of the end of the data, filterable by segment and risk band,
- shows the segment profiles and how the model was validated.

### 6. Power BI dashboard: [`dashboard/`](dashboard/)
`Customer Segmentation and Churn Dashboard.pbix` has four pages, built on the tables in `reports/powerbi/`:
- **Overview:** revenue, customers, orders, average order value, monthly trends, top countries and products
- **Customer Segments:** churn rate and size per segment, segment profiles, suggested actions
- **Churn Risk:** every customer's churn probability, with segment and risk-band slicers and a segment × risk matrix
- **Model Performance:** out-of-time results, cross-validation and feature importance

The same report is also saved as a Power BI Project (`.pbip`, plain-text JSON), so changes to it can be reviewed in Git. To point it at your own copy of the data, change the `DataFolder` parameter in Power Query.

## Project structure

```
├── app.py                         # Streamlit app
├── dashboard/                     # Power BI report (.pbix + .pbip project)
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_customer_segmentation.ipynb
│   └── 04_churn_prediction.ipynb
├── src/                           # shared code used by notebooks, app and tests
│   ├── config.py                  #   paths, constants, feature lists
│   ├── cleaning.py                #   cleaning + cancellation netting
│   ├── features.py                #   snapshot features and churn labels
│   ├── segments.py                #   rule-based segment naming, scoring
│   └── plots.py                   #   chart style
├── tests/test_pipeline.py         # unit tests (pytest)
├── models/                        # saved segmentation + churn models
├── reports/
│   ├── figures/                   # charts used in this README
│   └── powerbi/                   # exported tables (customer scores, segments, metrics)
└── data/raw/                      # put data.csv here (not tracked)
```

## Run it

```bash
git clone https://github.com/pratyusa2712-creator/ecommerce-customer-segmentation-churn.git
cd ecommerce-customer-segmentation-churn

# App only
pip install -r requirements.txt
streamlit run app.py

# Full analysis
pip install -r requirements-dev.txt
# download data.csv from https://www.kaggle.com/datasets/carrie1/ecommerce-data into data/raw/
# then run notebooks 01 → 04 in order
pytest -q
```

## Limitations
- One year of data from one retailer, with only two non-overlapping 90-day snapshots available for train and test.
- The 30% / 60% risk-band cut-offs are illustrative and should be tuned to real campaign costs and margins.
- Segments are useful groupings of a continuum (silhouette ≈ 0.25), not sharply separated natural clusters.

## Tools
Python · pandas · NumPy · scikit-learn · Matplotlib · Streamlit · Power BI · pytest · joblib

---
**Pratyusa Ghosh**. Built from a capstone project for the Data Science & AI programme at Boston Institute of Analytics.
