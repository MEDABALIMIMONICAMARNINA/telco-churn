import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Telco Churn Dashboard", layout="wide")

@st.cache_data
def load():
    return pd.read_csv("outputs/predictions.csv")

df = load()

st.title("Customer Churn Risk Dashboard")
st.caption("Predictions on a held-out test set (20% of customers). Risk scores rank customers relative to each other; they are not calibrated probabilities.")

# ---- Sidebar filters ----
st.sidebar.header("Filters")
contracts = st.sidebar.multiselect(
    "Contract", df["Contract"].unique(), default=list(df["Contract"].unique())
)
tiers = st.sidebar.multiselect(
    "Risk tier", ["High", "Medium", "Low"], default=["High", "Medium", "Low"]
)
view = df[df["Contract"].isin(contracts) & df["risk_tier"].isin(tiers)]

# ---- KPIs ----
c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers", f"{len(view):,}")
c2.metric("Actual churn rate", f"{view['actual_churn'].mean():.1%}")
c3.metric("Avg risk score", f"{view['churn_probability'].mean():.1%}")
c4.metric("High-risk customers", f"{(view['risk_tier'] == 'High').sum():,}")

# ---- Charts ----
left, right = st.columns(2)

with left:
    by_contract = view.groupby("Contract")["actual_churn"].mean().reset_index()
    st.plotly_chart(
        px.bar(by_contract, x="Contract", y="actual_churn",
               title="Churn rate by contract", labels={"actual_churn": "Churn rate"}),
        use_container_width=True,
    )

with right:
    tier_counts = view["risk_tier"].value_counts().reindex(["High", "Medium", "Low"]).reset_index()
    tier_counts.columns = ["risk_tier", "customers"]
    st.plotly_chart(
        px.bar(tier_counts, x="risk_tier", y="customers", title="Customers by risk tier",
               color="risk_tier",
               color_discrete_map={"High": "#d62728", "Medium": "#ff7f0e", "Low": "#2ca02c"}),
        use_container_width=True,
    )

left2, right2 = st.columns(2)

with left2:
    st.plotly_chart(
        px.histogram(view, x="tenure", color=view["actual_churn"].map({0: "Stayed", 1: "Churned"}),
                     nbins=30, title="Tenure distribution", barmode="overlay", opacity=0.7),
        use_container_width=True,
    )

with right2:
    drivers = view[view["risk_tier"] == "High"]["top_driver"].value_counts().head(8).reset_index()
    drivers.columns = ["driver", "customers"]
    st.plotly_chart(
        px.bar(drivers, x="customers", y="driver", orientation="h",
               title="Top churn driver among high-risk customers"),
        use_container_width=True,
    )

# ---- Top at-risk table ----
st.subheader("Top 50 at-risk customers")
cols = ["customerID", "churn_probability", "risk_tier", "top_driver",
        "Contract", "tenure", "MonthlyCharges"]
st.dataframe(
    view.sort_values("churn_probability", ascending=False).head(50)[cols].rename(columns={"churn_probability": "risk_score"}),
    use_container_width=True, hide_index=True,
)

# ---- Business impact calculator ----
st.subheader("Retention campaign impact")
a, b, c, d = st.columns(4)
pct = a.slider("Target top X% by risk", 5, 50, 20, step=5)
success = b.slider("Offer success rate", 5, 60, 25, step=5) / 100
cost = c.number_input("Cost per offer ($)", value=20.0, step=5.0)
months = d.number_input("Months of revenue retained", value=12, step=1)

ranked = df.sort_values("churn_probability", ascending=False)
targeted = ranked.head(int(len(ranked) * pct / 100))
captured = targeted["actual_churn"].sum()
total_churners = df["actual_churn"].sum()
revenue_saved = (targeted[targeted["actual_churn"] == 1]["MonthlyCharges"].sum()
                 * success * months)
campaign_cost = len(targeted) * cost

m1, m2, m3, m4 = st.columns(4)
m1.metric("Customers targeted", f"{len(targeted):,}")
m2.metric("Churners captured", f"{captured:,} of {total_churners:,}")
m3.metric("Revenue retained", f"${revenue_saved:,.0f}")
m4.metric("Net benefit", f"${revenue_saved - campaign_cost:,.0f}")
st.caption("Estimates use the test set only; adjust the assumptions to match a real campaign.")
