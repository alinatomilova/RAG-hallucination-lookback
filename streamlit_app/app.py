import re
import torch
import streamlit as st
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = "welcngoodbye/modernbert-ragtruth-hallucination"

st.set_page_config(page_title="RAG Hallucination Detector", page_icon="🔎")
st.markdown("""<style>
.stApp {background: #F0F8FF ;}
header[data-testid="stHeader"] {background: transparent;}
.hero {background: linear-gradient(90deg, #161057, #7B4FD6); padding: 1.4rem 1.6rem;
       border-radius: 16px; margin-bottom: 1.2rem; box-shadow: 0 6px 18px rgba(51,51,178,.25);}
.hero h1 {color: white; margin: 0; padding: 0; font-size: 2rem;}
.hero p {color: #E8E4FF; margin: .4rem 0 0;}
.stTextArea textarea, .stTextInput input {background: #CAC7E9; color: #1F1F3D; border: none; border-radius: 8px; padding: none}
.stButton button {background: linear-gradient(90deg, #3333B2, #413995); color: white;
                  border: none; border-radius: 10px; padding: .6rem;}
.card {padding: .6rem; border-radius: 8px;
       color: white; font-size: 1.0rem; font-weight: 400; text-align: center;}
[data-testid="stMetric"] {background: white; border-radius: 12px; padding: .8rem 1rem;}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the model...")
def load_model():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, dtype=torch.float32)
    return tok, model.eval()


def predict(context, question, answer):
    tok, model = load_model()
    first = f"{context}\n\nQuestion: {question}"
    enc = tok(first, answer, truncation="only_first", max_length=2048, return_tensors="pt")
    with torch.inference_mode():
        logits = model(**enc).logits[0]
    score = (logits[1] - logits[0]).item()
    threshold = getattr(model.config, "hallucination_threshold", 0.0)
    return score, threshold


def overlap(context, answer):
    words = lambda s: re.findall(r"\w+", s.lower())
    a, c = words(answer), set(words(context))
    return sum(w in c for w in a) / max(len(a), 1)


st.markdown('<div class="hero"><h1>🔎 RAG Hallucination Detector</h1>'
            '<p>Is the answer supported by the retrieved context? '
            'Fine-tuned ModernBERT-base, English only.</p></div>', unsafe_allow_html=True)

context = st.text_area("Context", height=200)
question = st.text_input("Question")
answer = st.text_area("Answer", height=100)

if st.button("Check the answer", use_container_width=True):
    if not (context.strip() and question.strip() and answer.strip()):
        st.warning("Please fill in all three fields.")
    else:
        score, threshold = predict(context, question, answer)
        flagged = score >= threshold
        color = "#8B0000" if flagged else "#2E8B57"
        verdict = "Possible hallucination" if flagged else "No hallucination detected"
        st.markdown(f'<div class="card" style="background:{color}">{verdict}</div>',
                    unsafe_allow_html=True)
        left, right = st.columns(2)
        left.metric("Model score", f"{torch.sigmoid(torch.tensor(score)).item():.2f}",
                    help="Uncalibrated score from 0 to 1, not an exact probability.")
        right.metric("Word overlap with context", f"{overlap(context, answer):.0%}")
        st.caption(f"Decision threshold: {torch.sigmoid(torch.tensor(threshold)).item():.2f}")

st.caption("Research demo trained on RAGTruth QA only. It often flags correct answers, "
           "especially on texts unlike the training data. Do not rely on its verdict.")
