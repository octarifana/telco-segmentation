# Telco Customer Segmentation Dashboard

Interactive Streamlit dashboard that segments 7,043 telecom customers with K-Means and
profiles each segment (size, churn, revenue, service mix).

Dataset: IBM *Telco Customer Churn* (`data/WA_Fn-UseC_-Telco-Customer-Churn.csv`, 21 columns).

## Result in brief

| Segment | Customers | Avg tenure | Avg monthly | Churn |
|---|---|---|---|---|
| Loyal Bundlers | 1,476 (21%) | 61 mo | $88 | 7.8% |
| Budget Phone-Only | 1,529 (22%) | 31 mo | $21 | 7.4% |
| DSL Mid-Tier | 1,660 (24%) | 21 mo | $51 | 26.0% |
| Fiber Month-to-Month | 2,378 (34%) | 24 mo | $88 | 50.8% |

The Fiber Month-to-Month segment holds 34% of customers but about 65% of churners and 76% of the
monthly revenue lost to churn, so it is the priority for retention.

## Method

1. Clean the data (11 blank `TotalCharges` belong to tenure-0 customers and are set to 0).
2. Build 12 features: tenure, monthly charges, number of add-ons, contract length, fiber / DSL
   indicators, phone service, senior citizen, partner, dependents, auto-pay, paperless billing.
   `TotalCharges` is left out because it is roughly tenure x monthly charges.
3. Standardise (z-score) and fit K-Means with k = 4 (20 starts, seed 42).
4. Name segments from their centroids with fixed rules.
5. Churn is **not** used for clustering; it is only used afterwards to check the segments.

Caveat: the average silhouette width is about 0.22 for every k from 2 to 8, so customers form a
continuum rather than sharply separated groups. k = 4 was chosen for interpretability. See the
**Method** tab in the app for the elbow and silhouette charts.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy (GitHub + Streamlit Community Cloud)

1. Create a new GitHub repository and push this folder (keep `data/` and `.streamlit/` in the repo):
   ```bash
   git init
   git add .
   git commit -m "Telco customer segmentation dashboard"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git push -u origin main
   ```
2. Go to <https://share.streamlit.io>, sign in with GitHub and choose **Create app**.
3. Select the repository, branch `main`, and main file path `app.py`, then **Deploy**.
4. Copy the public `*.streamlit.app` URL; that is the link to submit.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit dashboard (UI and charts) |
| `segmentation.py` | Cleaning, features, K-Means, segment naming, summaries |
| `data/` | Raw dataset |
| `requirements.txt` | Python dependencies |
| `.streamlit/config.toml` | Light theme (the chart palette is validated for a white background) |

## Notes

- Currency in the dataset is not stated; charges are shown with a `$` sign.
- Filters in the sidebar change which customers are shown. The segments themselves stay fixed.
- Suggested actions on the *Segment profiles* tab are hypotheses, not proven causes of churn.
