"""
Tab 5 – Golden Parameters
Engineer's Recommendation cheat sheet for Coding, Storytelling, and RAG.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st


def render() -> None:
    st.header("🏆 Engineer's Recommendation — Golden Parameter Cheat Sheet")

    st.markdown(
        "Based on empirical observations from the grid search experiments, "
        "the following parameter configurations are recommended for common "
        "production use-cases."
    )

    golden = pd.DataFrame(
        [
            {
                "Use-Case": "💻 Code Generation",
                "Temperature": "0.0 – 0.2",
                "Top-K": "1 – 10",
                "Top-P": "0.90 – 0.95",
                "Rationale": (
                    "Deterministic / near-greedy decoding minimises syntax errors. "
                    "Very low T keeps the model on the highest-probability tokens."
                ),
            },
            {
                "Use-Case": "📖 Storytelling / Creative Writing",
                "Temperature": "0.7 – 1.0",
                "Top-K": "40 – 100",
                "Top-P": "0.90 – 0.95",
                "Rationale": (
                    "Moderate randomness introduces vocabulary diversity without "
                    "entering the hallucination zone. Top-P adapts the candidate "
                    "pool to context richness."
                ),
            },
            {
                "Use-Case": "🔍 RAG / Factual Q&A",
                "Temperature": "0.0 – 0.3",
                "Top-K": "5 – 20",
                "Top-P": "0.85 – 0.90",
                "Rationale": (
                    "Low temperature keeps the model grounded in retrieved context. "
                    "Conservative nucleus prevents venturing beyond supported tokens."
                ),
            },
            {
                "Use-Case": "💬 Chatbot / Conversational",
                "Temperature": "0.5 – 0.8",
                "Top-K": "30 – 60",
                "Top-P": "0.90 – 0.95",
                "Rationale": (
                    "Balanced between factual accuracy and natural variety. "
                    "Avoids robotic repetition and wild tangents."
                ),
            },
            {
                "Use-Case": "📝 Summarization",
                "Temperature": "0.0 – 0.3",
                "Top-K": "5 – 15",
                "Top-P": "0.85 – 0.92",
                "Rationale": (
                    "Summaries should be faithful to the source. Low T and "
                    "conservative sampling keep outputs grounded and concise."
                ),
            },
        ]
    )

    st.table(golden.set_index("Use-Case"))

    st.divider()
    st.subheader("Key Takeaways")
    st.markdown(
        """
        1. **Temperature is the master knob.** It controls the entropy of the
           full distribution *before* any filtering. Values above **~1.2–1.4**
           cause noticeable degradation in structured tasks (code, logic).

        2. **Top-K is a blunt instrument.** A fixed $k$ ignores context: in a
           highly constrained position (e.g., closing parenthesis), only 1–2
           tokens are valid, yet $k=50$ still samples from 50. Prefer **Top-P**
           for adaptive filtering.

        3. **Top-P (Nucleus) adapts dynamically.** It expands or contracts the
           candidate set based on the shape of the distribution, making it more
           robust across varying contexts within a single generation.

        4. **Combining Top-K + Top-P** is common in practice. Use Top-K as a
           safety ceiling (e.g., $k=50$) and Top-P as the fine-grained control
           (e.g., $p=0.92$).

        5. **For production systems**, always set a **repetition penalty** (1.0–1.2)
           alongside these parameters to reduce degenerate loops.
        """
    )
