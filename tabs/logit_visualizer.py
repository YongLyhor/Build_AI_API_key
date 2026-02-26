"""
Tab 1 – Logit Visualizer
Shows how temperature flattens the probability distribution.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from config import DEFAULT_LOGITS, DEFAULT_TEMPS
from utils import softmax, top_k_filter, top_p_filter


def render() -> None:
    st.header("Logit Visualizer – Probability Curve Flattening")
    st.markdown(
        "Observe how increasing **Temperature** flattens the probability "
        "distribution, making token selection increasingly uniform (and chaotic)."
    )

    col_plot, col_cfg = st.columns([3, 1])

    # ── Settings panel ───────────────────────────────────────────────────────
    with col_cfg:
        st.subheader("Settings")
        logit_input = st.text_area(
            "Raw logits (comma-separated)",
            value=DEFAULT_LOGITS,
            help="Simulated logit values from a model's final layer.",
        )
        temps_input = st.text_area(
            "Temperatures (comma-separated)", value=DEFAULT_TEMPS
        )
        show_topk = st.checkbox("Overlay Top-K filter", value=False)
        k_val = st.slider("K value for overlay", 1, 20, 5, key="logit_k")
        show_topp = st.checkbox("Overlay Top-P filter", value=False)
        p_val = st.slider("P value for overlay", 0.0, 1.0, 0.9, 0.05, key="logit_p")

    # ── Main plot ────────────────────────────────────────────────────────────
    with col_plot:
        try:
            logits = [float(x.strip()) for x in logit_input.split(",")]
            temps = [float(x.strip()) for x in temps_input.split(",")]
        except ValueError:
            st.error("Please enter valid numbers.")
            st.stop()

        token_labels = [f"Token {i}" for i in range(len(logits))]

        fig = go.Figure()
        for t in temps:
            probs = softmax(logits, t)
            if show_topk:
                probs = top_k_filter(probs, k_val)
            if show_topp:
                probs = top_p_filter(probs, p_val)
            fig.add_trace(
                go.Bar(x=token_labels, y=probs, name=f"T={t}", opacity=0.7)
            )

        fig.update_layout(
            barmode="group",
            title="Probability Distribution at Various Temperatures",
            xaxis_title="Token",
            yaxis_title="Probability",
            height=520,
            legend_title="Temperature",
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Entropy curve ────────────────────────────────────────────────────────
    st.subheader("Shannon Entropy vs. Temperature")
    fine_temps = np.arange(0.05, 2.55, 0.05)
    entropies = []
    for t in fine_temps:
        p = softmax(logits, t)
        ent = -np.sum(p * np.log2(p + 1e-12))
        entropies.append(ent)

    fig_ent = go.Figure()
    fig_ent.add_trace(
        go.Scatter(
            x=fine_temps,
            y=entropies,
            mode="lines+markers",
            line=dict(color="teal", width=2),
            marker=dict(size=4),
        )
    )
    fig_ent.update_layout(
        title="Entropy increases as Temperature flattens the distribution",
        xaxis_title="Temperature",
        yaxis_title="Entropy (bits)",
        height=350,
    )
    st.plotly_chart(fig_ent, use_container_width=True)
