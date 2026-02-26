"""
Configuration constants for the Latent Space Lab.
Models, default parameters, and available model registry.
"""

# ── Available Models via OpenRouter ──────────────────────────────────────────
AVAILABLE_MODELS: dict[str, str] = {
    "GPT-4o": "openai/gpt-4o",
    "GPT-4o-mini": "openai/gpt-4o-mini",
    "Llama 3.1 8B": "meta-llama/llama-3.1-8b-instruct",
    "Llama 3.1 70B": "meta-llama/llama-3.1-70b-instruct",
    "Mistral Large": "mistralai/mistral-large",
    "Claude 3.5 Sonnet": "anthropic/claude-3.5-sonnet",
}

# ── Defaults ─────────────────────────────────────────────────────────────────
DEFAULT_MODEL_1 = "GPT-4o"
DEFAULT_MODEL_2 = "Llama 3.1 8B"
DEFAULT_MAX_TOKENS = 512

# ── Scenario A defaults ─────────────────────────────────────────────────────
SCENARIO_A_PROMPT = (
    "Write a Python function to calculate the Eigenvalues of a 4x4 matrix "
    "without using NumPy."
)
SCENARIO_A_K = 50
SCENARIO_A_P = 1.0
SCENARIO_A_T_START = 0.0
SCENARIO_A_T_END = 2.0
SCENARIO_A_T_STEP = 0.2

# ── Scenario B defaults ─────────────────────────────────────────────────────
SCENARIO_B_PROMPT = (
    "Summarize the history of Angkor Wat in the style of a 1920s hardboiled detective."
)
SCENARIO_B_T = 0.8
SCENARIO_B_K = 5
SCENARIO_B_P = 0.9

# ── Logit Visualizer defaults ───────────────────────────────────────────────
DEFAULT_LOGITS = "5.1, 4.8, 2.1, 1.2, 0.5, 0.2, 0.1, 0.05"
DEFAULT_TEMPS = "0.1, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0"
