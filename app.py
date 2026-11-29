"""Telco customer segmentation dashboard.

Run locally:   streamlit run app.py
The heavy lifting (cleaning, features, K-Means, naming) lives in segmentation.py.
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from segmentation import (
    BUDGET,
    DSL_MID,
    FEATURE_LABELS,
    FIBER_MTM,
    K,
    LOYAL,
    SEGMENT_ORDER,
    fit_segments,
    load_data,
    model_selection_table,
    segment_summary,
    zscore_profile,
)

st.set_page_config(
    page_title="Telco Customer Segmentation",
    page_icon="📊",
    layout="wide",
)

# --------------------------------------------------------------------- design tokens
# Palette validated with the dataviz validator (all-pairs, light surface).
INK, INK2 = "#191919", "#666666"
GRID, BASE, SURFACE = "#e7e7e7", "#c2c2c2", "#ffffff"
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"

# Colour follows the segment everywhere in the dashboard, never its rank.
SEG_COLOR = {
    LOYAL: "#257de0",  # blue
    BUDGET: "#00b894",  # aqua
    DSL_MID: "#f2a600",  # yellow
    FIBER_MTM: "#ec4647",  # red
}
# Second channel for the scatter plot (colour is never the only cue).
SEG_SYMBOL = {
    LOYAL: "circle",
    BUDGET: "diamond",
    DSL_MID: "square",
    FIBER_MTM: "triangle-up",
}
# Different hues from the segment colours, used for composition (stacked) charts.
COMP_COLORS = ["#f47230", "#6a4ce2", "#ee7fac", "#008a17"]
COMP_TEXT = ["#191919", "#ffffff", "#191919", "#ffffff"]  # label colour inside each fill

# Diverging scale: blue (below average) - grey - red (above average).
DIVERGING = [
    [0.0, "#2370cd"],
    [0.25, "#89b0de"],
    [0.5, "#efefef"],
    [0.75, "#e69696"],
    [1.0, "#dc3c3d"],
]

SEGMENT_TEXT = {
    LOYAL: {
        "who": (
            "Long-standing customers (about five years on average) on 1-2 year contracts. "
            "They buy most add-ons, mostly pay automatically and rarely leave."
        ),
        "play": "Protect and grow: loyalty rewards, referral perks, early access to premium plans.",
    },
    BUDGET: {
        "who": (
            "Phone-only customers with no internet. Lowest bills, almost no add-ons, "
            "and very low churn."
        ),
        "play": "Keep cost-to-serve low; test an entry-level internet bundle as a cross-sell.",
    },
    DSL_MID: {
        "who": (
            "Newer DSL customers (under two years on average) on a mid-priced plan, mostly "
            "month-to-month, with moderate add-on uptake."
        ),
        "play": "Onboard and convert: contract-upgrade offers and add-on trials early in the lifecycle.",
    },
    FIBER_MTM: {
        "who": (
            "High-bill fiber customers on month-to-month contracts, mostly paying by electronic "
            "check, with few security or support add-ons. Highest churn and biggest revenue loss."
        ),
        "play": (
            "Retention first: contract-conversion discounts, auto-pay incentives, "
            "bundled tech support and security."
        ),
    },
}

COMPOSITION_VARS = {
    "Contract": "Contract",
    "Internet service": "InternetService",
    "Payment method": "PaymentMethod",
    "Tech support": "TechSupport",
    "Online security": "OnlineSecurity",
    "Streaming TV": "StreamingTV",
    "Multiple lines": "MultipleLines",
    "Paperless billing": "PaperlessBilling",
    "Has dependents": "Dependents",
}
CATEGORY_ORDER = {"Contract": ["Month-to-month", "One year", "Two year"]}


# ------------------------------------------------------------------------- helpers
def style(fig: go.Figure, height: int = 340, legend: bool = False) -> go.Figure:
    """Apply the shared chart look: thin marks, recessive grid, secondary-ink text."""
    fig.update_layout(
        height=height,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family=FONT, size=13, color=INK2),
        title=dict(font=dict(size=15, color=INK), x=0, xanchor="left"),
        margin=dict(l=8, r=8, t=56, b=70 if legend else 8),
        showlegend=legend,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.18,
            xanchor="left",
            x=0,
            title_text="",
            font=dict(color=INK2),
        ),
        hoverlabel=dict(
            bgcolor=SURFACE, bordercolor=BASE, font=dict(family=FONT, color=INK)
        ),
    )
    axis = dict(
        gridcolor=GRID,
        linecolor=BASE,
        zeroline=False,
        tickfont=dict(color=INK2),
        title_font=dict(color=INK2),
    )
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def swatch(name: str) -> str:
    return (
        f'<span style="display:inline-block;width:10px;height:10px;border-radius:50%;'
        f'background:{SEG_COLOR[name]};margin-right:6px;"></span>'
    )


def segment_key(names: list[str]) -> None:
    items = "".join(
        f'<span style="margin-right:20px;white-space:nowrap;">{swatch(n)}{n}</span>'
        for n in names
    )
    st.markdown(
        f'<div style="color:{INK2};font-size:0.9rem;margin:2px 0 10px;">{items}</div>',
        unsafe_allow_html=True,
    )


def overview_panels(summary: pd.DataFrame, overall_churn: float) -> go.Figure:
    """Three bar panels (size, churn, revenue lost) sharing one segment axis."""
    names = [s for s in SEGMENT_ORDER if s in summary.index]
    colors = [SEG_COLOR[n] for n in names]
    panels = [
        dict(
            col="Customers",
            title="Customers",
            text=[
                f"{summary.loc[n, 'Customers']:,.0f} ({summary.loc[n, '% of customers']:.0%})"
                for n in names
            ],
            fmt=",",
        ),
        dict(
            col="Churn rate",
            title=f"Churn rate (all customers: {overall_churn:.1%})",
            text=[f"{summary.loc[n, 'Churn rate']:.1%}" for n in names],
            fmt=".0%",
        ),
        dict(
            col="Monthly revenue lost to churn",
            title="Monthly revenue lost to churn",
            text=[
                f"${summary.loc[n, 'Monthly revenue lost to churn'] / 1000:,.1f}K"
                for n in names
            ],
            fmt="$~s",
        ),
    ]
    fig = make_subplots(
        rows=1,
        cols=3,
        shared_yaxes=True,
        horizontal_spacing=0.06,
        subplot_titles=[p["title"] for p in panels],
    )
    for i, p in enumerate(panels, start=1):
        vals = summary.loc[names, p["col"]]
        fig.add_trace(
            go.Bar(
                x=vals,
                y=names,
                orientation="h",
                marker=dict(color=colors, cornerradius=4),
                text=p["text"],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(color=INK),
                hovertemplate="%{y}<br>%{text}<extra></extra>",
                showlegend=False,
            ),
            row=1,
            col=i,
        )
        top = vals.max() * 1.5 if vals.max() > 0 else 1
        fig.update_xaxes(range=[0, top], tickformat=p["fmt"], nticks=4, row=1, col=i)
    fig.update_annotations(font=dict(size=14, color=INK))  # subplot titles
    style(fig, height=320)
    fig.update_yaxes(autorange="reversed", showgrid=False, title_text="")
    fig.update_xaxes(title_text="")
    fig.update_layout(bargap=0.35, margin=dict(l=8, r=8, t=60, b=8))
    return fig


# ---------------------------------------------------------------------------- data
@st.cache_data(show_spinner="Fitting customer segments...")
def get_segments():
    df = load_data()
    out, info = fit_segments(df)
    return out, info["X"], info["Z"], info["explained"]


@st.cache_data(show_spinner="Comparing 2-8 clusters...")
def get_selection(Z):
    return model_selection_table(Z)


data, X_full, Z_full, explained = get_segments()

# -------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Filters")
    seg_sel = st.multiselect("Segment", SEGMENT_ORDER, default=SEGMENT_ORDER)
    contract_opts = ["Month-to-month", "One year", "Two year"]
    contract_sel = st.multiselect("Contract", contract_opts, default=contract_opts)
    internet_opts = ["DSL", "Fiber optic", "No"]
    internet_sel = st.multiselect("Internet service", internet_opts, default=internet_opts)
    tenure_sel = st.slider("Tenure (months)", 0, 72, (0, 72))
    churn_sel = st.radio("Churn status", ["All customers", "Churned", "Stayed"])

mask = (
    data["Segment"].isin(seg_sel)
    & data["Contract"].isin(contract_sel)
    & data["InternetService"].isin(internet_sel)
    & data["tenure"].between(*tenure_sel)
)
if churn_sel == "Churned":
    mask &= data["ChurnFlag"] == 1
elif churn_sel == "Stayed":
    mask &= data["ChurnFlag"] == 0
fdf = data[mask]

with st.sidebar:
    st.caption(f"Showing **{len(fdf):,}** of {len(data):,} customers")
    st.divider()
    st.caption(
        "Dataset: IBM Telco Customer Churn (7,043 customers, 21 columns). "
        "Segments are fixed (K-Means, k = 4); filters only change which customers are displayed."
    )

# --------------------------------------------------------------------------- header
st.title("Telco Customer Segmentation")
st.caption(
    f"K-Means clustering on {len(FEATURE_LABELS)} customer features, {K} segments. "
    "Churn is used only to check the segments, not to build them."
)

if fdf.empty:
    st.warning("No customers match the current filters. Widen the filters in the sidebar.")
    st.stop()

summary = segment_summary(fdf)
present = [s for s in SEGMENT_ORDER if s in summary.index]

tab_overview, tab_profiles, tab_explore, tab_data, tab_method = st.tabs(
    ["Overview", "Segment profiles", "Explore", "Data", "Method"]
)

# ------------------------------------------------------------------------- overview
with tab_overview:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Customers", f"{len(fdf):,}")
    c2.metric("Churn rate", f"{fdf['ChurnFlag'].mean():.1%}")
    c3.metric("Avg tenure", f"{fdf['tenure'].mean():.1f} mo")
    c4.metric("Avg monthly charge", f"${fdf['MonthlyCharges'].mean():.2f}")
    c5.metric("Monthly revenue", f"${fdf['MonthlyCharges'].sum():,.0f}")

    lost = summary["Monthly revenue lost to churn"]
    if lost.sum() > 0:
        top = lost.idxmax()
        churners = fdf[fdf["ChurnFlag"] == 1]
        st.info(
            f"**{top}** is {summary.loc[top, '% of customers']:.0%} of the customers in this view "
            f"but {(churners['Segment'] == top).mean():.0%} of the churners and "
            f"{lost[top] / lost.sum():.0%} of the monthly revenue lost to churn."
        )

    segment_key(present)

    show(overview_panels(summary, fdf["ChurnFlag"].mean()))
    st.caption(
        "Monthly revenue lost to churn = sum of the monthly charges of customers who churned. "
        "It is a historical figure, not a forecast."
    )

# --------------------------------------------------------------------------- profiles
with tab_profiles:
    segment_key(present)
    cols = st.columns(len(present))
    for col, name in zip(cols, present):
        r = summary.loc[name]
        with col.container(border=True):
            st.markdown(f"{swatch(name)}**{name}**", unsafe_allow_html=True)
            st.caption(f"{int(r['Customers']):,} customers · {r['% of customers']:.0%} of this view")
            m1, m2 = st.columns(2)
            m1.metric("Churn", f"{r['Churn rate']:.1%}")
            m2.metric("Avg monthly", f"${r['Avg monthly charges']:.0f}")
            st.write(SEGMENT_TEXT[name]["who"])
            st.markdown(f"**Suggested play:** {SEGMENT_TEXT[name]['play']}")
    st.caption(
        "Descriptions summarise each segment across the full customer base. "
        "Suggested plays are hypotheses to test, not proven causes of churn."
    )

    z = zscore_profile(fdf, X_full).loc[present].T
    fig = go.Figure(
        go.Heatmap(
            z=z.values,
            x=list(z.columns),
            y=list(z.index),
            zmin=-1.5,
            zmax=1.5,
            colorscale=DIVERGING,
            xgap=2,
            ygap=2,
            colorbar=dict(
                title=dict(text="SD vs all customers", font=dict(color=INK2, size=12)),
                tickvals=[-1.5, 0, 1.5],
                ticktext=["-1.5", "0", "+1.5"],
                tickfont=dict(color=INK2),
                thickness=12,
                len=0.6,
            ),
            hovertemplate="%{x}<br>%{y}: %{z:+.2f} SD<extra></extra>",
        )
    )
    for i, feat in enumerate(z.index):
        for j, seg in enumerate(z.columns):
            v = z.iloc[i, j]
            fig.add_annotation(
                x=seg,
                y=feat,
                text="0.00" if abs(v) < 0.005 else f"{v:+.2f}",
                showarrow=False,
                font=dict(size=12, color="#ffffff" if abs(v) >= 1.0 else INK),
            )
    fig.update_layout(title="How each segment differs from the average customer (in standard deviations)")
    style(fig, height=520)
    fig.update_yaxes(autorange="reversed", showgrid=False, title_text="")
    fig.update_xaxes(showgrid=False, title_text="", side="top")
    fig.update_layout(margin=dict(l=8, r=8, t=96, b=8))
    show(fig)
    st.caption(
        "Red = above the all-customer average, blue = below. Values are segment means of the "
        "clustering features, measured in standard deviations of the full customer base."
    )

    st.subheader("Segment summary")
    table = summary.reset_index().rename(
        columns={"Monthly revenue lost to churn": "Revenue lost to churn"}
    )[
        [
            "Segment",
            "Customers",
            "% of customers",
            "Avg tenure (months)",
            "Avg monthly charges",
            "Avg add-ons (of 6)",
            "Avg total charges",
            "Churn rate",
            "Monthly revenue",
            "Revenue lost to churn",
        ]
    ]
    st.dataframe(
        table.style.format(
            {
                "Customers": "{:,.0f}",
                "% of customers": "{:.0%}",
                "Avg tenure (months)": "{:.1f}",
                "Avg monthly charges": "${:,.2f}",
                "Avg add-ons (of 6)": "{:.2f}",
                "Avg total charges": "${:,.0f}",
                "Churn rate": "{:.1%}",
                "Monthly revenue": "${:,.0f}",
                "Revenue lost to churn": "${:,.0f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )

# ---------------------------------------------------------------------------- explore
with tab_explore:
    pc1, pc2 = explained
    fig = px.scatter(
        fdf,
        x="PC1",
        y="PC2",
        color="Segment",
        symbol="Segment",
        color_discrete_map=SEG_COLOR,
        symbol_map=SEG_SYMBOL,
        category_orders={"Segment": SEGMENT_ORDER},
        opacity=0.6,
        hover_data={
            "PC1": False,
            "PC2": False,
            "tenure": True,
            "MonthlyCharges": ":.2f",
            "Contract": True,
            "Churn": True,
        },
        title="Customers projected onto the first two principal components",
    )
    fig.update_traces(marker=dict(size=7, line=dict(width=0.8, color=SURFACE)))
    style(fig, height=520, legend=True)
    fig.update_xaxes(title_text=f"PC1 ({pc1:.0%} of variance)")
    fig.update_yaxes(title_text=f"PC2 ({pc2:.0%} of variance)")
    show(fig)
    st.caption(
        f"The two components capture only {pc1 + pc2:.0%} of the variance in the 12 features, "
        "so segments that overlap here can still differ on dimensions this view hides."
    )

    left, right = st.columns(2)
    for col, (var, label) in zip(
        (left, right),
        (("tenure", "Tenure (months)"), ("MonthlyCharges", "Monthly charges ($)")),
    ):
        fig = px.box(
            fdf,
            x=var,
            y="Segment",
            color="Segment",
            orientation="h",
            color_discrete_map=SEG_COLOR,
            category_orders={"Segment": SEGMENT_ORDER},
            points=False,
            title=f"{label} by segment",
        )
        fig.update_traces(line_width=1.5)
        style(fig, height=320)
        fig.update_yaxes(autorange="reversed", title_text="", showgrid=False)
        fig.update_xaxes(title_text=label)
        with col:
            show(fig)

    st.subheader("What each segment is made of")
    choice = st.selectbox("Break the segments down by", list(COMPOSITION_VARS))
    col_name = COMPOSITION_VARS[choice]
    mix = (
        pd.crosstab(fdf["Segment"], fdf[col_name], normalize="index")
        .reindex(present)
        .reset_index()
        .melt(id_vars="Segment", var_name=choice, value_name="Share")
    )
    levels = CATEGORY_ORDER.get(choice, sorted(fdf[col_name].unique()))
    levels = [lv for lv in levels if lv in set(mix[choice])]
    fig = px.bar(
        mix,
        x="Share",
        y="Segment",
        color=choice,
        orientation="h",
        barmode="stack",
        category_orders={"Segment": SEGMENT_ORDER, choice: levels},
        color_discrete_sequence=COMP_COLORS,
        text=[f"{s:.0%}" if s >= 0.08 else "" for s in mix["Share"]],
        title=f"{choice} mix within each segment",
    )
    fig.update_traces(
        marker_line_color=SURFACE,
        marker_line_width=2,
        textposition="inside",
        hovertemplate="%{y}<br>%{fullData.name}: %{x:.1%}<extra></extra>",
    )
    for i, level in enumerate(levels):
        fig.update_traces(textfont_color=COMP_TEXT[i % 4], selector=dict(name=level))
    style(fig, height=340, legend=True)
    fig.update_yaxes(autorange="reversed", title_text="", showgrid=False)
    fig.update_xaxes(
        title_text="",
        tickformat=".0%",
        range=[0, 1],
        tickvals=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
    )
    show(fig)

# ------------------------------------------------------------------------------ data
with tab_data:
    st.write(f"{len(fdf):,} customers match the current filters.")
    show_cols = [
        "customerID",
        "Segment",
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "Contract",
        "InternetService",
        "PaymentMethod",
        "Churn",
    ]
    st.dataframe(fdf[show_cols], hide_index=True, width="stretch", height=420)

    d1, d2 = st.columns(2)
    d1.download_button(
        "Download filtered customers (CSV)",
        fdf.drop(columns=["PC1", "PC2", "ChurnFlag"]).to_csv(index=False).encode("utf-8"),
        file_name="telco_customers_segmented.csv",
        mime="text/csv",
    )
    d2.download_button(
        "Download segment summary (CSV)",
        summary.reset_index().to_csv(index=False).encode("utf-8"),
        file_name="telco_segment_summary.csv",
        mime="text/csv",
    )

# ---------------------------------------------------------------------------- method
with tab_method:
    st.subheader("How the segments were built")
    st.markdown(
        """
1. **Cleaning.** 11 customers have a blank `TotalCharges`; all have tenure 0 (not billed yet), so it is set to 0.
2. **Features (12).** Tenure, monthly charges, number of add-on services (0-6), contract length (0/1/2 years),
   fiber and DSL indicators, phone service, senior citizen, partner, dependents, automatic payment and paperless billing.
   `TotalCharges` is excluded because it is roughly tenure x monthly charges and would double-count both.
3. **Scaling.** All features are z-scored so that no variable dominates only because of its units.
4. **Clustering.** K-Means with k = 4, 20 random starts, fixed seed (42) so results are reproducible.
5. **Naming.** Each cluster is named from its centroid by fixed rules (longest tenure, lowest bill, fiber share), not by the arbitrary cluster number.
6. **Sanity check.** Churn was held out of the clustering. The segments still differ strongly on it (7% to 51%), which suggests they capture behaviour that matters to the business.
"""
    )

    sel = get_selection(Z_full)
    f1, f2 = st.columns(2)
    for col, metric, title in (
        (f1, "Inertia", "Elbow: within-cluster sum of squares"),
        (f2, "Silhouette", "Average silhouette width"),
    ):
        fig = go.Figure(
            go.Scatter(
                x=sel["k"],
                y=sel[metric],
                mode="lines+markers",
                line=dict(color=SEG_COLOR[LOYAL], width=2),
                marker=dict(size=9, color=SEG_COLOR[LOYAL], line=dict(width=2, color=SURFACE)),
                hovertemplate="k = %{x}<br>" + metric + " = %{y:.3f}<extra></extra>",
            )
        )
        chosen = sel[sel["k"] == K].iloc[0]
        fig.add_annotation(
            x=K,
            y=chosen[metric],
            text=f"k = {K} (used)",
            showarrow=True,
            arrowcolor=INK2,
            ax=0,
            ay=-34,
            font=dict(color=INK, size=12),
        )
        fig.update_layout(title=title)
        style(fig, height=300)
        fig.update_xaxes(title_text="Number of clusters (k)", dtick=1)
        fig.update_yaxes(title_text=metric)
        if metric == "Silhouette":
            # Show the real scale: a zoomed axis would make 0.01 differences look dramatic.
            fig.update_yaxes(range=[0, 0.5])
        with col:
            show(fig)

    sil_k = float(sel.loc[sel["k"] == K, "Silhouette"].iloc[0])
    st.markdown(
        f"""
**Why k = 4?** There is no sharp elbow: inertia keeps falling smoothly as k grows, and the silhouette
stays within a narrow band (about 0.20-0.23) for every k from 2 to 8, so neither statistic singles out
one value. k = 4 was chosen for interpretability: it cleanly separates fiber, DSL, phone-only and
long-tenure customers, and each group is large enough (21-34% of customers) to act on.

**Limitations to mention in the report**
- The silhouette width at k = {K} is only {sil_k:.2f}. Customers form a continuum rather than sharply separated clusters, so the segments are a useful lens, not natural boundaries.
- K-Means treats the binary and ordinal features as if they were numeric and assumes roughly round clusters. K-Prototypes or Gower distance with hierarchical clustering are worthwhile alternatives.
- The data is a single snapshot. Differences in churn between segments are associations, not proof of what causes customers to leave.
"""
    )
