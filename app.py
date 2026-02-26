"""
Latent Space Lab - Stress-Testing Stochastic Decoding (T, k, p)
================================================================
Homework #2 - AI Engineer (Advanced Level) - Instructor: Sophal Chan

Entry point: $ streamlit run app.py
"""

import streamlit as st

from config import AVAILABLE_MODELS, DEFAULT_MAX_TOKENS, DEFAULT_MODEL_1, DEFAULT_MODEL_2
from openrouter_client import get_client
from tabs import comparison_table, golden_params, logit_visualizer, scenario_a, scenario_b

# -- Page config ---------------------------------------------------------------
st.set_page_config(
    page_title="Latent Space Lab - Stochastic Decoding Stress Test",
    page_icon="\U0001f52c",
    layout="wide",
)

# -- Sidebar -------------------------------------------------------------------
with st.sidebar:
    st.title("\u2699\ufe0f Configuration")

    api_key_input = st.text_input(
        "OpenRouter API Key",
        type="password",
        help="Paste your OpenRouter API key (overrides .env)",
    )

    # Build the OpenRouter client (uses .env key as fallback)
    client = get_client(api_key=api_key_input or None)

    st.divider()
    model_1_name = st.selectbox(
        "Model 1", list(AVAILABLE_MODELS.keys()),
        index=list(AVAILABLE_MODELS.keys()).index(DEFAULT_MODEL_1),
    )
    model_2_name = st.selectbox(
        "Model 2", list(AVAILABLE_MODELS.keys()),
        index=list(AVAILABLE_MODELS.keys()).index(DEFAULT_MODEL_2),
    )
    model_1_id = AVAILABLE_MODELS[model_1_name]
    model_2_id = AVAILABLE_MODELS[model_2_name]

    st.divider()
    max_tokens = st.slider("Max Tokens", 64, 1024, DEFAULT_MAX_TOKENS, step=64)

# -- Header --------------------------------------------------------------------
st.title("\U0001f52c Latent Space Lab - Stress-Testing Stochastic Decoding")
st.markdown(
    '''
    **Homework #2 - AI Engineer (Advanced) - Instructor: Sophal Chan**

    This interactive lab lets you empirically observe how **Temperature (}T})**,
    **Top-K (}k})**, and **Top-P (}p})** reshape the probability distribution and
    affect model outputs across two different model families via **OpenRouter**.
    '''
)

# -- Tabs ----------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "\U0001f4ca Logit Visualizer",
        "\U0001f9ea Scenario A - Logic vs Hallucination",
        "\U0001f9ea Scenario B - Nucleus Efficiency",
        "\U0001f4cb Comparison Table",
        "\U0001f3c6 Golden Parameters",
    ]
)

with tab1:
    logit_visualizer.render()

with tab2:
    scenario_a.render(client, model_1_name, model_1_id, model_2_name, model_2_id, max_tokens)

with tab3:
    scenario_b.render(client, model_1_name, model_1_id, model_2_name, model_2_id, max_tokens)

with tab4:
    comparison_table.render(client, model_1_name, model_1_id, model_2_name, model_2_id, max_tokens)

with tab5:
    golden_params.render()

# -- Footer --------------------------------------------------------------------
st.divider()
st.caption(
    "Latent Space Lab - Homework #2 - AI Engineer (Advanced Level) - "
    "Instructor: Sophal Chan - Built with Streamlit + OpenRouter (openai SDK)"
)
