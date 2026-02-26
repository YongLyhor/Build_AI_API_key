"""
Tab 4 – Comparison Table
Head-to-head runs with preset parameter sets across two models.
"""

from __future__ import annotations

import streamlit as st
from openai import OpenAI

from openrouter_client import query_model


# ── Parameter presets ────────────────────────────────────────────────────────
PRESETS = [
    {
        "label": "High T Creative (T=1.8, p=1.0)",
        "T": 1.8,
        "k": None,
        "p": 1.0,
        "prompt": (
            "Write a Python function to calculate the Eigenvalues "
            "of a 4x4 matrix without using NumPy."
        ),
        "question": "Which model stayed coherent longer?",
    },
    {
        "label": "Greedy (T=0.1, k=1)",
        "T": 0.1,
        "k": 1,
        "p": None,
        "prompt": (
            "Write a Python function to calculate the Eigenvalues "
            "of a 4x4 matrix without using NumPy."
        ),
        "question": "Is the output identical (Greedy)?",
    },
    {
        "label": "Balanced (T=0.7, p=0.9)",
        "T": 0.7,
        "k": None,
        "p": 0.9,
        "prompt": (
            "Summarize the history of Angkor Wat in the style of a "
            "1920s hardboiled detective."
        ),
        "question": "Which model is more creative?",
    },
]


def render(
    client: OpenAI,
    model_1_name: str,
    model_1_id: str,
    model_2_name: str,
    model_2_id: str,
    max_tokens: int,
) -> None:
    st.header("📋 Model Comparison Table")
    st.markdown("Run head-to-head comparisons with specific parameter sets.")

    custom_prompt = st.text_area(
        "Custom prompt (leave blank to use defaults per preset)",
        value="",
        key="comp_prompt",
    )

    selected = st.multiselect(
        "Select parameter presets to run",
        [p["label"] for p in PRESETS],
        default=[p["label"] for p in PRESETS],
    )

    if st.button("🚀 Run Comparison", type="primary"):
        chosen = [p for p in PRESETS if p["label"] in selected]
        comp_results: list[dict] = []
        progress = st.progress(0)
        total = len(chosen) * 2

        for idx, preset in enumerate(chosen):
            prompt = custom_prompt if custom_prompt.strip() else preset["prompt"]
            t_safe = max(preset["T"], 0.01)

            with st.spinner(f'{preset["label"]} → {model_1_name}'):
                o1 = query_model(
                    client, model_1_id, prompt,
                    temperature=t_safe, top_k=preset["k"],
                    top_p=preset["p"], max_tokens=max_tokens,
                )
            progress.progress((idx * 2 + 1) / total)

            with st.spinner(f'{preset["label"]} → {model_2_name}'):
                o2 = query_model(
                    client, model_2_id, prompt,
                    temperature=t_safe, top_k=preset["k"],
                    top_p=preset["p"], max_tokens=max_tokens,
                )
            progress.progress((idx * 2 + 2) / total)

            comp_results.append(
                {
                    "Parameter Set": preset["label"],
                    model_1_name: o1,
                    model_2_name: o2,
                    "Research Question": preset["question"],
                }
            )

        progress.empty()
        st.session_state["comp_results"] = comp_results
        st.success("Done!")

    # ── Display results ──────────────────────────────────────────────────────
    if "comp_results" in st.session_state:
        for row in st.session_state["comp_results"]:
            st.subheader(row["Parameter Set"])
            st.info(f"❓ {row['Research Question']}")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"**{model_1_name}**")
                st.text_area(
                    "",
                    row[model_1_name],
                    height=250,
                    key=f"comp_{row['Parameter Set']}_m1",
                    disabled=True,
                )
            with c2:
                st.markdown(f"**{model_2_name}**")
                st.text_area(
                    "",
                    row[model_2_name],
                    height=250,
                    key=f"comp_{row['Parameter Set']}_m2",
                    disabled=True,
                )
            st.divider()
