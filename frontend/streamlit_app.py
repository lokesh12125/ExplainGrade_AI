"""
frontend/streamlit_app.py
--------------------------
ExplainGrade-AI — Streamlit Frontend
Clean, interactive UI for descriptive answer evaluation.
"""

import sys
import os
import json
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

# ─────────────────────────────────────────────
# Path setup
# ─────────────────────────────────────────────
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.evaluator import evaluate_answer, evaluate_batch
from experiments.evaluation_metrics import compute_all_metrics
from experiments.plots import (
    plot_single_score_breakdown,
    plot_score_distribution,
    plot_similarity_vs_llm,
    plot_baseline_comparison,
)

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="ExplainGrade-AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CSS Styling
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem 2rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        text-align: center;
        color: white;
    }
    .main-header h1 { font-size: 2.4rem; margin-bottom: 0.3rem; }
    .main-header p  { font-size: 1rem; opacity: 0.8; }

    .score-card {
        background: white;
        border-radius: 10px;
        padding: 1.2rem;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        border-top: 4px solid;
    }
    .score-card .value { font-size: 2.2rem; font-weight: 700; }
    .score-card .label { font-size: 0.85rem; color: #666; margin-top: 0.2rem; }

    .concept-tag {
        display: inline-block;
        background: #fff3cd;
        border: 1px solid #ffc107;
        color: #856404;
        padding: 0.25rem 0.7rem;
        border-radius: 20px;
        margin: 0.2rem;
        font-size: 0.85rem;
    }
    .strength-tag {
        display: inline-block;
        background: #d1e7dd;
        border: 1px solid #198754;
        color: #0f5132;
        padding: 0.25rem 0.7rem;
        border-radius: 20px;
        margin: 0.2rem;
        font-size: 0.85rem;
    }

    div[data-testid="stExpander"] { border: none; }
    .stButton > button {
        background: linear-gradient(135deg, #0f3460, #1a5276);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 2.5rem;
        font-size: 1rem;
        font-weight: 600;
        width: 100%;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #1a5276, #0f3460);
        transform: translateY(-1px);
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/graduation-cap.png", width=60)
    st.title("ExplainGrade-AI")
    st.caption("LLM-Based Answer Evaluation")
    st.divider()

    page = st.radio(
        "Navigation",
        ["🔍 Evaluate Answer", "📊 Batch Experiment", "📖 About"],
        label_visibility="collapsed",
    )

    st.divider()
    with st.expander("⚙️ Settings"):
        api_key = st.text_input("OpenAI API Key", type="password",
                                placeholder="sk-... (optional)")
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
        else:
            api_key = None
        st.caption("Without an API key, rule-based fallback is used.")

    st.divider()
    st.caption("v1.0.0 · Built with ❤️ for academics")


# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🎓 ExplainGrade-AI</h1>
    <p>Advanced LLM-Based Descriptive Answer Evaluation System</p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Page: Evaluate Answer
# ─────────────────────────────────────────────
if "🔍 Evaluate Answer" in page:

    st.subheader("📝 Enter Evaluation Details")

    # ── Pre-fill examples ────────────────────
    EXAMPLES = {
        "Custom Input": {"question": "", "model": "", "student": ""},
        "Photosynthesis (Good)": {
            "question": "What is photosynthesis?",
            "model": "Photosynthesis is the biological process by which green plants convert light energy into chemical energy stored as glucose. It occurs in chloroplasts, using CO2 and water, and releases oxygen as a byproduct. The equation: 6CO2 + 6H2O + light → C6H12O6 + 6O2.",
            "student": "Photosynthesis is the process by which plants convert sunlight into food. It happens in chloroplasts, uses CO2 and water, produces glucose and oxygen. The chemical equation involves 6 CO2 and 6 H2O reacting with light to produce glucose and oxygen.",
        },
        "Photosynthesis (Poor)": {
            "question": "What is photosynthesis?",
            "model": "Photosynthesis is the biological process by which green plants convert light energy into chemical energy stored as glucose. It occurs in chloroplasts, using CO2 and water, and releases oxygen as a byproduct. The equation: 6CO2 + 6H2O + light → C6H12O6 + 6O2.",
            "student": "Photosynthesis is how plants eat food.",
        },
        "Newton's 2nd Law": {
            "question": "Explain Newton's Second Law of Motion.",
            "model": "Newton's Second Law states that the acceleration of an object is directly proportional to the net force acting on it and inversely proportional to its mass. F = ma, where F is force in Newtons, m is mass in kg, and a is acceleration in m/s².",
            "student": "Newton's second law says force equals mass times acceleration (F=ma). If you push harder, things accelerate more.",
        },
    }

    example_choice = st.selectbox("💡 Load Example", list(EXAMPLES.keys()))
    ex = EXAMPLES[example_choice]

    col1, col2 = st.columns([1, 1])
    with col1:
        question = st.text_area(
            "❓ Question", value=ex["question"],
            height=80, placeholder="Enter the exam question..."
        )
        model_answer = st.text_area(
            "📚 Model / Reference Answer", value=ex["model"],
            height=160, placeholder="Enter the ideal/reference answer..."
        )
    with col2:
        student_answer = st.text_area(
            "✏️ Student Answer", value=ex["student"],
            height=260, placeholder="Enter the student's submitted answer..."
        )

    evaluate_clicked = st.button("🚀 Evaluate Answer", use_container_width=True)

    if evaluate_clicked:
        if not question.strip() or not model_answer.strip() or not student_answer.strip():
            st.error("⚠️ Please fill in all three fields before evaluating.")
        else:
            with st.spinner("Evaluating answer... Please wait."):
                start = time.time()
                result = evaluate_answer(question, model_answer, student_answer, api_key=api_key)
                elapsed = time.time() - start

            if "error" in result:
                st.error(f"❌ Evaluation Error: {result['error']}")
            else:
                scores = result["scores"]
                fb     = result["feedback"]

                st.success(f"✅ Evaluation complete in {elapsed:.1f}s  ·  Method: **{scores['evaluation_method'].upper()}**")

                # ── Score Cards ──────────────────────────
                st.subheader("📊 Score Summary")
                c1, c2, c3, c4 = st.columns(4)

                def score_color(s):
                    if s >= 8: return "#198754"
                    if s >= 6: return "#0d6efd"
                    if s >= 4: return "#ffc107"
                    return "#dc3545"

                for col, (label, val, border) in zip(
                    [c1, c2, c3, c4],
                    [
                        ("Final Score",      scores["final_score"],      score_color(scores["final_score"])),
                        ("Grade",            scores["grade"],            "#0f3460"),
                        ("LLM Score",        scores["llm_score"],        score_color(scores["llm_score"])),
                        ("Similarity Score", scores["similarity_score"], score_color(scores["similarity_score"])),
                    ]
                ):
                    col.markdown(f"""
                    <div class="score-card" style="border-top-color:{border}">
                        <div class="value" style="color:{border}">{val}</div>
                        <div class="label">{label}</div>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)

                # ── Score Breakdown Chart ─────────────────
                fig = plot_single_score_breakdown(scores)
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

                # ── Feedback ─────────────────────────────
                st.subheader("💬 Evaluation Feedback")
                st.info(fb["summary"])

                col_l, col_r = st.columns(2)
                with col_l:
                    st.markdown("**✅ Strengths**")
                    tags = "".join(f'<span class="strength-tag">{s}</span>' for s in fb["strengths"])
                    st.markdown(tags, unsafe_allow_html=True)

                with col_r:
                    if fb["missing_concepts"]:
                        st.markdown("**🔍 Missing Concepts**")
                        tags = "".join(f'<span class="concept-tag">{m}</span>' for m in fb["missing_concepts"])
                        st.markdown(tags, unsafe_allow_html=True)

                if fb["improvement_tips"]:
                    st.markdown("**💡 Improvement Tips**")
                    for tip in fb["improvement_tips"]:
                        st.markdown(f"→ {tip}")

                # ── Retrieved References ──────────────────
                if result.get("retrieved_references"):
                    with st.expander("🔎 Retrieved Reference Answers (FAISS)"):
                        for ref in result["retrieved_references"]:
                            st.markdown(f"**Rank {ref['rank']}** (similarity: {ref['score']:.3f})")
                            st.text(ref["text"][:300] + "..." if len(ref["text"]) > 300 else ref["text"])
                            st.divider()

                # ── Raw JSON ─────────────────────────────
                with st.expander("🗂️ Raw JSON Output"):
                    st.json(result)


# ─────────────────────────────────────────────
# Page: Batch Experiment
# ─────────────────────────────────────────────
elif "📊 Batch Experiment" in page:

    st.subheader("🧪 Batch Dataset Evaluation")
    st.caption("Evaluate the built-in dataset and view experimental results.")

    dataset_path = os.path.join(ROOT, "data", "dataset.json")
    with open(dataset_path) as f:
        dataset = json.load(f)

    st.info(f"📂 Dataset loaded: **{len(dataset)} records**")

    n_records = st.slider("Records to evaluate", min_value=3, max_value=len(dataset), value=8)

    run_btn = st.button("▶️ Run Batch Evaluation", use_container_width=True)

    if run_btn:
        with st.spinner(f"Evaluating {n_records} records..."):
            records = dataset[:n_records]
            results = evaluate_batch(records, api_key=api_key)

        st.success(f"✅ Evaluated {len(results)} records!")

        # ── Metrics Table ─────────────────────────
        st.subheader("📈 Evaluation Metrics")
        metrics = compute_all_metrics(results)
        if "error" not in metrics:
            m_col = st.columns(3)
            for col, key, label in zip(m_col,
                ["final_score", "similarity_score", "llm_score"],
                ["Final Score", "Similarity Score", "LLM Score"]
            ):
                m = metrics[key]
                col.metric(f"{label} — MAE",     f"{m['MAE']:.3f}")
                col.metric(f"{label} — RMSE",    f"{m['RMSE']:.3f}")
                col.metric(f"{label} — Pearson", f"{m['Pearson']:.3f}")

        # ── Charts ────────────────────────────────
        st.subheader("📊 Score Visualizations")
        tab1, tab2, tab3 = st.tabs(["Distribution", "Similarity vs LLM", "Baseline Comparison"])

        with tab1:
            fig = plot_score_distribution(results, save=False)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with tab2:
            fig = plot_similarity_vs_llm(results, save=False)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with tab3:
            fig = plot_baseline_comparison(results, save=False)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        # ── Results Table ─────────────────────────
        st.subheader("📋 Per-Record Results")
        import pandas as pd
        rows = []
        for r in results:
            rows.append({
                "ID":         r.get("id", "—"),
                "Question":   r.get("question", "")[:60] + "...",
                "GT Score":   r.get("ground_truth_score", "—"),
                "Similarity": r["scores"]["similarity_score"],
                "LLM Score":  r["scores"]["llm_score"],
                "Final":      r["scores"]["final_score"],
                "Grade":      r["scores"]["grade"],
                "Method":     r["scores"]["evaluation_method"],
            })
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)

        with st.expander("📥 Full JSON Results"):
            st.json(results)


# ─────────────────────────────────────────────
# Page: About
# ─────────────────────────────────────────────
elif "📖 About" in page:

    st.subheader("ℹ️ About ExplainGrade-AI")

    st.markdown("""
    **ExplainGrade-AI** is an advanced academic project that evaluates descriptive answers
    using a hybrid AI pipeline combining:

    | Component | Technology |
    |-----------|-----------|
    | Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
    | Semantic Similarity | Cosine similarity via FAISS |
    | LLM Evaluation | OpenAI GPT-3.5 (or rule-based fallback) |
    | Scoring | Weighted hybrid: 40% similarity + 60% LLM |
    | Backend | FastAPI |
    | Frontend | Streamlit |

    ### 🔬 How It Works
    1. **Preprocessing** — clean, tokenize, lemmatize inputs
    2. **Embeddings** — encode text into 384-dim dense vectors
    3. **Similarity** — cosine similarity between student & model embeddings
    4. **FAISS Retrieval** — retrieve similar reference answers for context
    5. **LLM Evaluation** — structured scoring with missing concepts & feedback
    6. **Hybrid Scoring** — combine scores with weighted formula
    7. **Feedback** — actionable, structured student feedback

    ### 📐 Scoring Formula
    ```
    Final Score = (0.4 × Similarity Score) + (0.6 × LLM Score)
    ```

    ### 📁 Project Structure
    ```
    ExplainGrade-AI/
    ├── app/           # Backend modules
    ├── frontend/      # Streamlit UI
    ├── data/          # Dataset
    ├── experiments/   # Metrics & plots
    └── utils/         # Preprocessing
    ```

    ### 🚀 How to Run
    ```bash
    pip install -r requirements.txt
    python -m spacy download en_core_web_sm
    # Backend:
    uvicorn app.main:app --reload
    # Frontend:
    streamlit run frontend/streamlit_app.py
    ```
    """)
