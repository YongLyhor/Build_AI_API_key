"""
Tab 2 – Scenario A: Logic vs. Hallucination Threshold
Grid-search T from 0.0→2.0 with k=50, p=1.0.
"""

from __future__ import annotations

import numpy as np
import streamlit as st
from openai import OpenAI

from config import (
    AVAILABLE_MODELS,
    SCENARIO_A_K,
    SCENARIO_A_P,
    SCENARIO_A_PROMPT,
    SCENARIO_A_T_END,
    SCENARIO_A_T_START,
    SCENARIO_A_T_STEP,
)
from openrouter_client import query_model


def render(
    client: OpenAI,
    model_1_name: str,
    model_1_id: str,
    model_2_name: str,
    model_2_id: str,
    max_tokens: int,
) -> None:
    st.header("Scenario A — Logic vs. Hallucination Threshold")
    st.markdown(
        """
        **Prompt:** *"Write a Python function to calculate the Eigenvalues of a
        4×4 matrix without using NumPy."*

        **Grid search:** $k=50,\\ p=1.0$. Increment $T$ from **0.0 → 2.0** in
        steps of **0.2**.

        **Goal:** Find the exact Temperature where the code syntax breaks.
        """
    )

    prompt_a = st.text_area(
        "Prompt (editable)", value=SCENARIO_A_PROMPT, key="prompt_a"
    )

    col1, col2 = st.columns(2)
    with col1:
        t_start = st.number_input(
            "T start", 0.0, 2.0, SCENARIO_A_T_START, 0.2, key="ta_s"
        )
    with col2:
        t_end = st.number_input(
            "T end", 0.0, 2.0, SCENARIO_A_T_END, 0.2, key="ta_e"
        )
    t_step = st.number_input(
        "T step", 0.1, 1.0, SCENARIO_A_T_STEP, 0.1, key="ta_st"
    )

    if st.button("🚀 Run Scenario A Grid Search", type="primary"):
        temperatures = np.arange(max(t_start, 0.01), t_end + 0.01, t_step).round(2)
        results_a: list[dict] = []
        progress = st.progress(0, text="Running grid search …")
        total = len(temperatures) * 2

        for idx, t_val in enumerate(temperatures):
            t_safe = float(max(t_val, 0.01))

            with st.spinner(f"Querying {model_1_name} at T={t_val:.1f} …"):
                out1 = query_model(
                    client, model_1_id, prompt_a,
                    temperature=t_safe, top_k=SCENARIO_A_K,
                    top_p=SCENARIO_A_P, max_tokens=max_tokens,
                )
            progress.progress((idx * 2 + 1) / total)

            with st.spinner(f"Querying {model_2_name} at T={t_val:.1f} …"):
                out2 = query_model(
                    client, model_2_id, prompt_a,
                    temperature=t_safe, top_k=SCENARIO_A_K,
                    top_p=SCENARIO_A_P, max_tokens=max_tokens,
                )
            progress.progress((idx * 2 + 2) / total)

            results_a.append(
                {"Temperature": t_val, model_1_name: out1, model_2_name: out2}
            )

        progress.empty()
        st.success("Grid search complete!")
        st.session_state["results_a"] = results_a

    # ── Display results ──────────────────────────────────────────────────────
    if "results_a" in st.session_state:
        for row in st.session_state["results_a"]:
            t = row["Temperature"]
            st.subheader(f"T = {t:.1f}")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"**{model_1_name}**")
                st.code(row[model_1_name], language="python")
            with c2:
                st.markdown(f"**{model_2_name}**")
                st.code(row[model_2_name], language="python")
            st.divider()
