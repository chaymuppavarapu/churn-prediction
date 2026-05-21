from __future__ import annotations

import os
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from app.data import FEATURE_COLUMNS, REQUIRED_COLUMNS, create_synthetic_dataset
from app.model import (
    load_or_train,
    local_factor_contributions,
    predict_churn_probability,
    retrain_with_data,
)
from app.rag import ChurnRAG, default_churn_patterns


st.set_page_config(page_title="Churn Risk Dashboard", layout="wide")
st.title("Churn Prediction Dashboard")
st.caption("Enter user behavior values and get a clear churn prediction with explanation.")

model_bundle = load_or_train()
rag_engine = ChurnRAG(default_churn_patterns())
df = create_synthetic_dataset(n_samples=2000)

if "model_bundle" not in st.session_state:
    st.session_state["model_bundle"] = model_bundle
if "training_data_path" not in st.session_state:
    st.session_state["training_data_path"] = "synthetic (default)"

st.subheader("Upload Real CSV and Retrain")
uploaded_file = st.file_uploader("Upload churn CSV", type=["csv"])
if uploaded_file is not None:
    uploaded_df = pd.read_csv(uploaded_file)
    missing = [c for c in REQUIRED_COLUMNS if c not in uploaded_df.columns]
    if missing:
        st.error(f"CSV is missing required columns: {missing}")
    else:
        st.success("CSV schema looks valid.")
        st.dataframe(uploaded_df.head(10), use_container_width=True)
        if st.button("Retrain Model with Uploaded CSV"):
            os.makedirs("data", exist_ok=True)
            saved_path = os.path.join("data", "uploaded_training_data.csv")
            uploaded_df.to_csv(saved_path, index=False)
            try:
                st.session_state["model_bundle"] = retrain_with_data(data_path=saved_path, seed=42)
                st.session_state["training_data_path"] = saved_path
                st.success("Model retrained successfully with uploaded CSV.")
            except Exception as exc:
                st.error(f"Retraining failed: {exc}")

model_bundle = st.session_state["model_bundle"]
st.caption(f"Current training data source: {st.session_state['training_data_path']}")

left, right = st.columns(2)

with left:
    st.subheader("Churn Distribution")
    churn_rate = df["churn_label"].mean()
    st.metric("Overall Churn Rate", f"{churn_rate:.2%}")
    counts = df["churn_label"].value_counts().sort_index()
    fig1, ax1 = plt.subplots()
    ax1.bar(["Retained (0)", "Churned (1)"], [counts.get(0, 0), counts.get(1, 0)])
    ax1.set_ylabel("Users")
    st.pyplot(fig1)

with right:
    st.subheader("Feature Importance")
    imp_df = (
        pd.DataFrame(
            [
                {"feature": k, "importance": v}
                for k, v in model_bundle.feature_importance.items()
            ]
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    fig2, ax2 = plt.subplots()
    ax2.barh(imp_df["feature"], imp_df["importance"])
    ax2.invert_yaxis()
    ax2.set_xlabel("Importance")
    st.pyplot(fig2)

st.subheader("User-Level Churn Explanation")
sample = df.sample(1, random_state=42).iloc[0].to_dict()

with st.form("user_inputs_form"):
    user_id = st.text_input("User ID", value=str(sample["user_id"]))
    c1, c2, c3 = st.columns(3)
    with c1:
        session_count = st.number_input("session_count", min_value=0, value=int(sample["session_count"]), step=1)
        last_active_days = st.number_input(
            "last_active_days", min_value=0, value=int(sample["last_active_days"]), step=1
        )
    with c2:
        avg_session_time = st.number_input(
            "avg_session_time", min_value=0.0, value=float(sample["avg_session_time"]), step=0.1
        )
        purchase_frequency = st.number_input(
            "purchase_frequency", min_value=0.0, value=float(sample["purchase_frequency"]), step=0.1
        )
    with c3:
        support_tickets = st.number_input(
            "support_tickets", min_value=0, value=int(sample["support_tickets"]), step=1
        )
    analyze = st.form_submit_button("Analyze User", type="primary")

inputs = {
    "session_count": float(session_count),
    "last_active_days": float(last_active_days),
    "avg_session_time": float(avg_session_time),
    "purchase_frequency": float(purchase_frequency),
    "support_tickets": float(support_tickets),
}

if analyze:
    payload = {"user_id": user_id, **inputs}
    prob = predict_churn_probability(model_bundle, payload)
    risk = "HIGH" if prob >= 0.75 else "MEDIUM" if prob >= 0.45 else "LOW"
    local = local_factor_contributions(model_bundle, payload, top_k=3)
    factor_names = [name for name, _ in local]
    explanation, retrieved = rag_engine.explain_with_rag(
        user_payload=payload,
        churn_probability=prob,
        key_factors=factor_names,
        top_k=3,
    )

    st.markdown("### Prediction Result")
    m1, m2, m3 = st.columns(3)
    m1.metric("User ID", user_id)
    m2.metric("Churn Probability", f"{prob:.2%}")
    m3.metric("Risk Level", risk)
    st.progress(min(max(float(prob), 0.0), 1.0), text=f"Risk score: {prob:.2%}")

    st.markdown("### Entered Values")
    entered_df = pd.DataFrame([payload]).set_index("user_id")
    st.dataframe(entered_df, use_container_width=True)

    st.markdown("### Key Factors")
    factor_df = pd.DataFrame(local, columns=["factor", "contribution"]).sort_values(
        "contribution", key=lambda s: s.abs(), ascending=False
    )
    st.dataframe(factor_df, use_container_width=True)

    st.markdown("### Explanation")
    st.write(explanation)

    st.caption("Retrieved RAG patterns:")
    for item in retrieved:
        st.markdown(f"- {item}")
