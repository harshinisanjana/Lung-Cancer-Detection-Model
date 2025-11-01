# streamlit_app.py
import streamlit as st
import numpy as np
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import preprocess_input
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import pickle

st.set_page_config(page_title="Lung Cancer Detection", layout="wide")
st.title("🫁 Lung Cancer Detection Dashboard")

# App-wide constants and helpers
DEFAULT_CLASSES = [
    'adenocarcinoma',
    'large.cell.carcinoma',
    'normal',
    'squamous.cell.carcinoma',
]

# -----------------------------
# Load model
# -----------------------------
@st.cache_resource
def load_trained_model():
    try:
        model = load_model('best_model.h5')  # your best saved ResNet model
        return model
    except FileNotFoundError:
        st.warning("Trained model file 'best_model.h5' not found. Upload a model to use the prediction UI.")
        return None
    except Exception as e:
        st.warning(f"Could not load trained model: {e}")
        return None

model = load_trained_model()

# -----------------------------
# Load training history (pickle or dict)
# -----------------------------
@st.cache_data
def load_history():
    # Return plain dicts (serializable) even if pickles are missing so the app doesn't crash
    head_path = 'history_head.pkl'
    ft_path = 'history_ft.pkl'
    head_hist = None
    ft_hist = None

    if os.path.exists(head_path):
        try:
            with open(head_path, 'rb') as f:
                head_hist = pickle.load(f)
        except Exception as e:
            st.warning(f"Failed to load {head_path}: {e}")

    if os.path.exists(ft_path):
        try:
            with open(ft_path, 'rb') as f:
                ft_hist = pickle.load(f)
        except Exception as e:
            st.warning(f"Failed to load {ft_path}: {e}")

    # If either history is missing, replace with empty history dicts to keep downstream plotting safe.
    empty_hist = {'accuracy': [], 'val_accuracy': [], 'loss': [], 'val_loss': []}

    def normalize(h):
        if h is None:
            return empty_hist
        # Some histories use 'acc'/'val_acc' keys; coerce to expected keys.
        return {
            'accuracy': list(h.get('accuracy', h.get('acc', [])) or []),
            'val_accuracy': list(h.get('val_accuracy', h.get('val_acc', [])) or []),
            'loss': list(h.get('loss', []) or []),
            'val_loss': list(h.get('val_loss', []) or []),
        }

    return normalize(head_hist), normalize(ft_hist)

history_head, history_ft = load_history()

# -----------------------------
# Load test predictions CSV for confusion matrix
# -----------------------------
@st.cache_data
def load_test_preds():
    csv_path = 'test_predictions_aligned.csv'
    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path)
            return df
        except Exception as e:
            st.warning(f"Could not read {csv_path}: {e}")
            return pd.DataFrame(columns=['image', 'actual', 'predicted'])
    else:
        st.info(f"{csv_path} not found — confusion matrix and per-class metrics will be empty until predictions are available.")
        return pd.DataFrame(columns=['image', 'actual', 'predicted'])

df_test = load_test_preds()
classes = (
    sorted(df_test['actual'].dropna().unique())
    if len(df_test.index) and 'actual' in df_test
    else DEFAULT_CLASSES
)

# -----------------------------
# Navigation
st.sidebar.header("Navigation")
page = st.sidebar.radio(
    "Go to",
    options=["Predict", "Evaluation", "Assistant"],
)

# Sidebar extras: Theme toggle and Model info
st.sidebar.divider()
with st.sidebar.expander("About model"):
    st.write("Status:", "Loaded" if model is not None else "Not loaded")
    if model is not None:
        try:
            st.write("Parameters:", f"{model.count_params():,}")
        except Exception:
            pass
    st.write("Classes:")
    for c in classes:
        st.write("•", c)

# Sidebar: Upload image (only shows on Predict page)
uploaded_file = None
if page == "Predict":
    st.sidebar.header("Upload a CT Image")
    uploaded_file = st.sidebar.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

# -----------------------------
# PREDICT PAGE
# -----------------------------
if page == "Predict":
    st.subheader("Model Inference")
    if model is None:
        st.info("Model is not loaded. Ensure `best_model.h5` exists in the project root.")
    if uploaded_file and model is not None:
        col_left, col_right = st.columns([1, 1])
        with col_left:
            img = image.load_img(uploaded_file, target_size=(224,224))
            st.image(img, caption="Uploaded Image", use_container_width=True)

        x = image.img_to_array(img)
        x = np.expand_dims(x, axis=0)
        x = preprocess_input(x)

        preds = model.predict(x)[0]
        pred_idx = int(np.argmax(preds))
        pred_class = classes[pred_idx] if pred_idx < len(classes) else str(pred_idx)
        pred_conf = float(preds[pred_idx])

        with col_right:
            m1, m2 = st.columns(2)
            m1.metric("Predicted Class", pred_class)
            m2.metric("Confidence", f"{pred_conf*100:.2f}%")

            st.markdown("**Class Probabilities**")
            prob_df = pd.DataFrame({'Class': classes, 'Probability': preds})
            # Show as horizontal progress bars for readability
            for _, row in prob_df.sort_values('Probability', ascending=False).iterrows():
                st.write(f"{row['Class']}")
                st.progress(min(max(float(row['Probability']), 0.0), 1.0))

            with st.expander("Show table"):
                st.dataframe(prob_df.sort_values('Probability', ascending=False), use_container_width=True)
    else:
        # Landing content to make the dashboard feel informative even before upload
        c1, c2, c3 = st.columns(3)
        c1.metric("Model loaded", "Yes" if model is not None else "No")
        c2.metric("Classes", f"{len(classes)}")
        c3.metric("Test samples", f"{len(df_test)}")

        st.markdown("### Get started")
        st.write("Upload a CT image from the left sidebar to see predictions and class probabilities.")

        if not df_test.empty and 'actual' in df_test:
            st.markdown("### Test set class distribution")
            dist = df_test['actual'].value_counts().reindex(classes, fill_value=0)
            st.bar_chart(dist)
        else:
            with st.expander("Where to find sample images?"):
                st.write("Place images under `archive/test/<class>/...` and optionally load `test_predictions_aligned.csv` for evaluation.")

 

# -----------------------------
# -----------------------------
# EVALUATION PAGE
# -----------------------------
if page == "Evaluation":
    st.header("Confusion Matrix & Per-Class Accuracy")
    if df_test.empty or 'actual' not in df_test or 'predicted' not in df_test:
        st.info("No test predictions available. Provide `test_predictions_aligned.csv` to see evaluation metrics.")
    else:
        cm = pd.crosstab(df_test['actual'], df_test['predicted'], rownames=['Actual'], colnames=['Predicted'], dropna=False)
        # Reindex to ensure square matrix with all classes
        cm = cm.reindex(index=classes, columns=classes, fill_value=0)

        c1, c2 = st.columns([1,1])
        with c1:
            st.subheader("Confusion Matrix")
            fig, ax = plt.subplots(figsize=(7,5))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
            st.pyplot(fig)
        with c2:
            st.subheader("Per-Class Accuracy")
            per_class_acc = (np.diag(cm)/cm.sum(axis=1).replace(0, np.nan)).fillna(0.0)
            acc_df = pd.DataFrame({'Class': cm.index, 'Accuracy': per_class_acc})
            st.bar_chart(acc_df.set_index('Class'))
            overall = (np.diag(cm).sum()/cm.values.sum()*100).round(2) if cm.values.sum() else 0.0
            st.metric("Overall Test Accuracy", f"{overall}%")

# -----------------------------
# -----------------------------
# ASSISTANT PAGE (simple local chatbot)
# -----------------------------
if page == "Assistant":
    st.header("What do these classes mean?")

    EXPLANATIONS = {
        "adenocarcinoma": (
            "Adenocarcinoma is a type of non–small cell lung cancer that starts in gland-like cells. "
            "It often appears in the outer parts of the lungs and is more common in people who have smoked, "
            "but it can also occur in non-smokers. Many patients are diagnosed earlier because it can cause small nodules "
            "found on scans."
        ),
        "squamous.cell.carcinoma": (
            "Squamous cell carcinoma is a non–small cell lung cancer that forms in the flat cells lining the airways. "
            "It tends to be located near the central airways (the bronchi) and is strongly linked to smoking."
        ),
        "large.cell.carcinoma": (
            "Large cell carcinoma is a less common non–small cell lung cancer. Under the microscope the cells look large and "
            "don’t fit neatly into other subtypes. It can grow and spread faster than some other types."
        ),
        "normal": (
            "Normal means the image does not show patterns typical of these cancer categories. It does not rule out all disease; "
            "clinical judgment and further testing may still be needed."
        ),
    }

    def answer_question(q: str) -> str:
        ql = q.lower()
        # direct class questions
        for key in EXPLANATIONS.keys():
            if key.replace("_", " ") in ql or key in ql or key.replace(".", " ") in ql:
                return EXPLANATIONS[key]
        # general FAQs
        if any(w in ql for w in ["what is lung cancer", "lung cancer", "types of lung cancer"]):
            return (
                "The main groups are non–small cell lung cancer (NSCLC) and small cell lung cancer (SCLC). "
                "This app focuses on NSCLC subtypes: adenocarcinoma, squamous cell carcinoma, and large cell carcinoma."
            )
        if any(w in ql for w in ["risk", "cause", "smoking"]):
            return (
                "Major risk factors include smoking (current and past), secondhand smoke, radon, air pollution, and certain workplace exposures."
            )
        if any(w in ql for w in ["symptom", "signs"]):
            return (
                "Common symptoms include a persistent cough, coughing up blood, chest pain, shortness of breath, and unexplained weight loss. "
                "Many of these can be caused by non-cancer conditions too."
            )
        if any(w in ql for w in ["screen", "ct", "scan", "early detect"]):
            return (
                "Low-dose CT screening may be recommended for some adults with a significant smoking history. Talk to a clinician to see if you qualify."
            )
        # fallback
        return (
            "I can explain what the predicted class names mean in simple terms. Try asking about "
            "'adenocarcinoma', 'squamous cell carcinoma', 'large cell carcinoma', or 'normal'."
        )

    # Chat history
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Starter suggestions
    with st.expander("Quick questions"):
        cols = st.columns(3)
        examples = [
            "What is adenocarcinoma?",
            "Explain squamous cell carcinoma",
            "What does 'normal' mean here?",
            "Types of lung cancer",
            "Common symptoms",
            "Does smoking cause lung cancer?",
        ]
        for i, ex in enumerate(examples):
            if cols[i % 3].button(ex, key=f"ex_{i}"):
                st.session_state.chat_history.append(("user", ex))
                st.session_state.chat_history.append(("assistant", answer_question(ex)))

    for role, msg in st.session_state.chat_history:
        with st.chat_message(role):
            st.write(msg)

    prompt = st.chat_input("Ask about a class or lung cancer in general…")
    if prompt:
        st.session_state.chat_history.append(("user", prompt))
        reply = answer_question(prompt)
        st.session_state.chat_history.append(("assistant", reply))
        with st.chat_message("assistant"):
            st.write(reply)
