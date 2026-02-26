"""
Tab 3 – Scenario B: Nucleus (Top-P) Efficiency Test
Compare Fixed Top-K vs Dynamic Top-P at T=0.8.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from openai import OpenAI

from config import SCENARIO_B_K, SCENARIO_B_P, SCENARIO_B_PROMPT, SCENARIO_B_T
from openrouter_client import query_model
from utils import unique_word_ratio


def render(
    client: OpenAI,
    model_1_name: str,
    model_1_id: str,
    model_2_name: str,
    model_2_id: str,
    max_tokens: int,
) -> None:
    st.header("Scenario B — Nucleus (Top-P) Efficiency Test")
    st.markdown(
        """
        **Prompt:** *"Summarize the history of Angkor Wat in the style of a 1920s
        hardboiled detective."*

        **Config:** $T=0.8$. Compare **Fixed Top-K ($k=5$)** vs. **Dynamic
        Top-P ($p=0.9$)**.

        **Goal:** Show how Top-K(5) causes repetitive looping while Top-P allows
        creative vocabulary.
        """
    )

    prompt_b = st.text_area(
        "Prompt (editable)", value=SCENARIO_B_PROMPT, key="prompt_b"
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        temp_b = st.number_input("Temperature", 0.0, 2.0, SCENARIO_B_T, 0.1, key="tb")
    with col2:
        k_b = st.number_input("Top-K value", 1, 200, SCENARIO_B_K, key="kb")
    with col3:
        p_b = st.number_input("Top-P value", 0.0, 1.0, SCENARIO_B_P, 0.05, key="pb")

    num_runs = st.slider(
        "Number of runs per config (for consistency check)", 1, 5, 2, key="nruns_b"
    )

    if st.button("🚀 Run Scenario B Comparison", type="primary"):
        results_b: dict = {"topk": {}, "topp": {}}
        progress = st.progress(0, text="Running nucleus comparison …")
        total_steps = num_runs * 4
        step = 0

        for run_i in range(num_runs):
            # Top-K
            with st.spinner(f"[Run {run_i+1}] {model_1_name} Top-K={k_b} …"):
                out = query_model(
                    client, model_1_id, prompt_b,
                    temperature=max(temp_b, 0.01), top_k=k_b,
                    max_tokens=max_tokens,
                )
                results_b["topk"].setdefault(model_1_name, []).append(out)
            step += 1
            progress.progress(step / total_steps)

            with st.spinner(f"[Run {run_i+1}] {model_2_name} Top-K={k_b} …"):
                out = query_model(
                    client, model_2_id, prompt_b,
                    temperature=max(temp_b, 0.01), top_k=k_b,
                    max_tokens=max_tokens,
                )
                results_b["topk"].setdefault(model_2_name, []).append(out)
            step += 1
            progress.progress(step / total_steps)

            # Top-P
            with st.spinner(f"[Run {run_i+1}] {model_1_name} Top-P={p_b} …"):
                out = query_model(
                    client, model_1_id, prompt_b,
                    temperature=max(temp_b, 0.01), top_p=p_b,
                    max_tokens=max_tokens,
                )
                results_b["topp"].setdefault(model_1_name, []).append(out)
            step += 1
            progress.progress(step / total_steps)

            with st.spinner(f"[Run {run_i+1}] {model_2_name} Top-P={p_b} …"):
                out = query_model(
                    client, model_2_id, prompt_b,
                    temperature=max(temp_b, 0.01), top_p=p_b,
                    max_tokens=max_tokens,
                )
                results_b["topp"].setdefault(model_2_name, []).append(out)
            step += 1
            progress.progress(step / total_steps)

        progress.empty()
        st.success("Comparison complete!")
        st.session_state["results_b"] = results_b

    # ── Display results ──────────────────────────────────────────────────────
    if "results_b" in st.session_state:
        rb = st.session_state["results_b"]

        st.subheader(f"🔒 Fixed Top-K (k={k_b}) — T={temp_b}")
        for model_name in [model_1_name, model_2_name]:
            st.markdown(f"**{model_name}**")
            for i, txt in enumerate(rb["topk"].get(model_name, [])):
                with st.expander(f"Run {i+1}"):
                    st.write(txt)

        st.divider()

        st.subheader(f"🌀 Dynamic Top-P (p={p_b}) — T={temp_b}")
        for model_name in [model_1_name, model_2_name]:
            st.markdown(f"**{model_name}**")
            for i, txt in enumerate(rb["topp"].get(model_name, [])):
                with st.expander(f"Run {i+1}"):
                    st.write(txt)

        # ── Vocabulary diversity ─────────────────────────────────────────────
        st.divider()
        st.subheader("📈 Vocabulary Diversity Analysis")

        diversity_data = []
        for model_name in [model_1_name, model_2_name]:
            topk_texts = rb["topk"].get(model_name, [])
            topp_texts = rb["topp"].get(model_name, [])
            diversity_data.append(
                {
                    "Model": model_name,
                    "Top-K Unique Word Ratio": f"{unique_word_ratio(topk_texts):.3f}",
                    "Top-P Unique Word Ratio": f"{unique_word_ratio(topp_texts):.3f}",
                    "Top-K Avg Length (words)": (
                        f"{np.mean([len(t.split()) for t in topk_texts]):.0f}"
                        if topk_texts
                        else "N/A"
                    ),
                    "Top-P Avg Length (words)": (
                        f"{np.mean([len(t.split()) for t in topp_texts]):.0f}"
                        if topp_texts
                        else "N/A"
                    ),
                }
            )
        st.table(pd.DataFrame(diversity_data))
