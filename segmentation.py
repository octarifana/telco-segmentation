"""Customer segmentation for the Telco churn dataset.

Pure data / modelling code (no Streamlit) so it can be tested and reused in a notebook.

Pipeline
--------
1. Load the CSV and clean it (11 blank TotalCharges -> 0; they are tenure-0 customers).
2. Engineer 12 behavioural / contract / demographic features.
3. Standardise (z-score) and fit K-Means with K = 4.
4. Name each cluster from its centroid profile (rule-based, so names never depend on
   the arbitrary 0..3 label order that K-Means happens to return).
5. Project to 2 principal components for the scatter plot.

Churn is deliberately NOT used to build the segments. It is only used afterwards to
check whether the segments differ in behaviour that matters to the business.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path(__file__).parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
SEED = 42
K = 4

ADDON_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

# Display names for the 12 clustering features (used in the heatmap and Method tab).
FEATURE_LABELS = {
    "tenure": "Tenure (months)",
    "MonthlyCharges": "Monthly charges",
    "n_addons": "Add-on services (0-6)",
    "contract_len": "Contract length (0/1/2 yr)",
    "fiber": "Fiber optic internet",
    "dsl": "DSL internet",
    "phone": "Phone service",
    "senior": "Senior citizen",
    "partner": "Has partner",
    "dependents": "Has dependents",
    "autopay": "Automatic payment",
    "paperless": "Paperless billing",
}

# Segment names, in the fixed order used everywhere in the dashboard.
LOYAL = "Loyal Bundlers"
BUDGET = "Budget Phone-Only"
DSL_MID = "DSL Mid-Tier"
FIBER_MTM = "Fiber Month-to-Month"
SEGMENT_ORDER = [LOYAL, BUDGET, DSL_MID, FIBER_MTM]


# --------------------------------------------------------------------------- data
def load_data(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Read and clean the raw CSV. Adds n_addons and a 0/1 churn flag."""
    df = pd.read_csv(path)
    # 11 rows have a blank TotalCharges: all have tenure == 0 (not yet billed).
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df["n_addons"] = (df[ADDON_COLS] == "Yes").sum(axis=1)
    df["ChurnFlag"] = (df["Churn"] == "Yes").astype(int)
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """The 12 numeric features the clustering is based on.

    TotalCharges is left out on purpose: it is roughly tenure x MonthlyCharges, so
    including it would double-count those two variables.
    """
    return pd.DataFrame(
        {
            "tenure": df["tenure"],
            "MonthlyCharges": df["MonthlyCharges"],
            "n_addons": df["n_addons"],
            "contract_len": df["Contract"].map(
                {"Month-to-month": 0, "One year": 1, "Two year": 2}
            ),
            "fiber": (df["InternetService"] == "Fiber optic").astype(int),
            "dsl": (df["InternetService"] == "DSL").astype(int),
            "phone": (df["PhoneService"] == "Yes").astype(int),
            "senior": df["SeniorCitizen"],
            "partner": (df["Partner"] == "Yes").astype(int),
            "dependents": (df["Dependents"] == "Yes").astype(int),
            "autopay": df["PaymentMethod"].str.contains("automatic").astype(int),
            "paperless": (df["PaperlessBilling"] == "Yes").astype(int),
        }
    )


# ------------------------------------------------------------------- segmentation
def name_segments(centroids: pd.DataFrame) -> dict[int, str]:
    """Map raw cluster ids to names using centroid (original-unit) means.

    Rules are applied in order, each on the clusters not yet named:
      longest average tenure   -> Loyal Bundlers
      lowest monthly charges   -> Budget Phone-Only
      higher fiber share       -> Fiber Month-to-Month
      whatever is left         -> DSL Mid-Tier
    """
    left = list(centroids.index)
    names: dict[int, str] = {}
    for label, column, pick in [
        (LOYAL, "tenure", "idxmax"),
        (BUDGET, "MonthlyCharges", "idxmin"),
        (FIBER_MTM, "fiber", "idxmax"),
    ]:
        chosen = getattr(centroids.loc[left, column], pick)()
        names[chosen] = label
        left.remove(chosen)
    names[left[0]] = DSL_MID
    return names


def fit_segments(df: pd.DataFrame, k: int = K, seed: int = SEED):
    """Fit K-Means and return (df_with_segments, info).

    info holds the pieces the dashboard needs: the feature matrix, the z-scored
    matrix, the PCA explained-variance ratios, the scaler and the model.
    """
    X = build_features(df)
    scaler = StandardScaler()
    Z = scaler.fit_transform(X)

    km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(Z)

    centroids = X.groupby(km.labels_).mean()
    names = name_segments(centroids)

    out = df.copy()
    out["Segment"] = pd.Categorical(
        pd.Series(km.labels_, index=df.index).map(names),
        categories=SEGMENT_ORDER,
        ordered=True,
    )

    pca = PCA(n_components=2, random_state=seed)
    pcs = pca.fit_transform(Z)
    out["PC1"], out["PC2"] = pcs[:, 0], pcs[:, 1]

    info = {
        "X": X,
        "Z": Z,
        "scaler": scaler,
        "model": km,
        "explained": pca.explained_variance_ratio_,
    }
    return out, info


def model_selection_table(Z: np.ndarray, ks=range(2, 9), seed: int = SEED) -> pd.DataFrame:
    """Inertia (elbow) and silhouette for each candidate k."""
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Z)
        sil = silhouette_score(Z, km.labels_, sample_size=5000, random_state=seed)
        rows.append({"k": k, "Inertia": km.inertia_, "Silhouette": sil})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------- profiling
def segment_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per segment with the headline business metrics."""
    g = df.groupby("Segment", observed=True)
    summary = pd.DataFrame(
        {
            "Customers": g.size(),
            "Avg tenure (months)": g["tenure"].mean(),
            "Avg monthly charges": g["MonthlyCharges"].mean(),
            "Avg add-ons (of 6)": g["n_addons"].mean(),
            "Avg total charges": g["TotalCharges"].mean(),
            "Churn rate": g["ChurnFlag"].mean(),
            "Monthly revenue": g["MonthlyCharges"].sum(),
            "Monthly revenue lost to churn": df[df["ChurnFlag"] == 1]
            .groupby("Segment", observed=True)["MonthlyCharges"]
            .sum(),
        }
    ).fillna(0.0)
    summary["% of customers"] = summary["Customers"] / summary["Customers"].sum()
    return summary


def zscore_profile(df: pd.DataFrame, X_full: pd.DataFrame) -> pd.DataFrame:
    """Segment means of each feature, in SD units of the FULL customer base.

    Using the full-base mean and SD keeps the colours comparable when the user
    filters the data in the sidebar.
    """
    X = build_features(df)
    means = X.groupby(df["Segment"], observed=True).mean()
    z = (means - X_full.mean()) / X_full.std(ddof=0)
    return z.rename(columns=FEATURE_LABELS)
