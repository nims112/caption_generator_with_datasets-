"""
AI Image Detector - Streamlit Web App (PyTorch)
Upload an image and get instant predictions!
"""

import streamlit as st
import numpy as np
import json
from PIL import Image

import torch
import torch.nn as nn
from torchvision import transforms, models

st.set_page_config(
    page_title="AI Image Detector",
    page_icon="🤖",
    layout="centered"
)

MODEL_PATH          = 'outputs/best_model.pth'
CLASS_INDICES_PATH  = 'outputs/class_indices.json'
IMG_SIZE            = 224
AI_THRESHOLD = 0.70  # was 0.65
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ─────────────────────────────────────────────
# MODEL DEFINITION (must match train.py)
# ─────────────────────────────────────────────
def build_model(num_classes):
    model = models.mobilenet_v2(weights=None)
    in_features = int(model.classifier[1].in_features)  # type: ignore
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(in_features, 256),
        nn.BatchNorm1d(256),
        nn.ReLU(),
        nn.Dropout(p=0.4),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Dropout(p=0.3),
        nn.Linear(128, num_classes)
    )
    return model


@st.cache_resource
def load_model():
    try:
        with open(CLASS_INDICES_PATH, 'r') as f:
            class_to_idx = json.load(f)

        idx_to_class = {v: k for k, v in class_to_idx.items()}
        num_classes  = len(class_to_idx)

        model = build_model(num_classes)
        state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
        model.load_state_dict(state_dict)
        model.to(DEVICE)
        model.eval()

        return model, idx_to_class, class_to_idx

    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        st.info("Please make sure you've trained the model first using 'python train.py'")
        return None, None, None


# ─────────────────────────────────────────────
# INFERENCE
# ─────────────────────────────────────────────
val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])


def preprocess_image(image: Image.Image) -> torch.Tensor:
    # Ensure RGB
    if image.mode != 'RGB':
        image = image.convert('RGB')
    # val_transform returns a Tensor, then we add batch dimension
    tensor: torch.Tensor = val_transform(image)  # type: ignore
    return tensor.unsqueeze(0).to(DEVICE)


def predict_image(model, image, idx_to_class, class_to_idx):
    tensor = preprocess_image(image)

    with torch.no_grad():
        outputs = model(tensor)
        probs   = torch.softmax(outputs, dim=1)[0]

    probs_dict = {
        idx_to_class[i]: float(probs[i].item() * 100)
        for i in range(len(idx_to_class))
    }

    # Threshold-based decision
    ai_index = class_to_idx.get('fake', class_to_idx.get('ai', class_to_idx.get('AI', None)))

    if ai_index is not None:
        ai_confidence = probs[ai_index].item()
        if ai_confidence >= AI_THRESHOLD:
            predicted_index = ai_index
        else:
            probs_copy = probs.clone()
            probs_copy[ai_index] = 0
            predicted_index = int(probs_copy.argmax().item())
    else:
        predicted_index = int(probs.argmax().item())

    predicted_class = idx_to_class[predicted_index]
    confidence      = probs[predicted_index].item() * 100

    return predicted_class, confidence, probs_dict


def get_confidence_label(confidence):
    if confidence >= 90:
        return "🎯 Very High Confidence", "info"
    elif confidence >= 70:
        return "✅ High Confidence", "info"
    elif confidence >= 50:
        return "⚠️ Moderate Confidence", "warning"
    else:
        return "⚠️ Low Confidence — results may be unreliable", "warning"


# ─────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────
def main():
    st.title("🤖 AI Image Detector")
    st.markdown("### Upload an image to detect if it's AI-generated or a real photograph")
    st.markdown("---")

    with st.spinner("Loading model..."):
        model, idx_to_class, class_to_idx = load_model()

    if model is None:
        st.stop()

    st.success("✅ Model loaded successfully!")
    st.info(f"ℹ️ Detection threshold: **{int(AI_THRESHOLD * 100)}%** — "
            f"Labeled AI-generated only if confidence exceeds this value.")

    st.markdown("### 📤 Upload Image")
    uploaded_file = st.file_uploader(
        "Choose an image (JPG, JPEG, PNG)",
        type=['jpg', 'jpeg', 'png'],
        help="Upload a clear image for best results"
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Original Image")
            st.image(image, use_column_width=True)

        with st.spinner("🔍 Analyzing image..."):
            predicted_class, confidence, probs_dict = predict_image(
                model, image, idx_to_class, class_to_idx
            )

        with col2:
            st.markdown("#### Prediction Results")

            # CIFAKE uses 'fake'/'real' as class names
            is_ai = predicted_class.lower() in ['fake', 'ai']
            if is_ai:
                st.error("🤖 **AI-Generated**")
            else:
                st.success("📷 **Real Photograph**")

            st.metric(label="Confidence Score", value=f"{confidence:.2f}%")
            st.progress(float(confidence) / 100.0)

            st.markdown("---")
            st.markdown("#### Interpretation")
            label, msg_type = get_confidence_label(confidence)
            if msg_type == "info":
                st.info(label)
            else:
                st.warning(label)

            if not is_ai and 50 <= confidence < AI_THRESHOLD * 100:
                st.warning("🔄 Model leaned toward AI but didn't meet the threshold — "
                           "classified as Real.")

        st.markdown("---")
        st.markdown("### 📊 Detailed Probability Breakdown")

        label_map = {'fake': '🤖 AI-Generated (Fake)', 'real': '📷 Real Photograph'}
        for class_name, probability in sorted(
            probs_dict.items(), key=lambda x: x[1], reverse=True
        ):
            display_name = label_map.get(class_name.lower(), class_name.upper())
            st.write(f"**{display_name}:** {probability:.2f}%")
            st.progress(float(probability) / 100.0)

    else:
        st.info("👆 Upload an image to get started!")
        st.markdown("---")
        st.markdown("### 📝 How to Use")
        st.markdown("""
        1. **Upload** an image using the file uploader above
        2. **Wait** for the model to analyze the image
        3. **View** the prediction and confidence score
        4. **Interpret** the results based on the confidence level
        """)

        st.markdown("### ℹ️ About This Project")
        st.markdown("""
        This AI Image Detector uses **PyTorch MobileNetV2** with fine-tuning
        to classify images as either AI-generated or real photographs.

        **Features:**
        - ✅ Fine-tuned MobileNetV2 for better real image detection
        - ✅ Threshold-based classification to reduce false positives
        - ✅ Confidence scores with interpretation
        - ✅ Detailed probability breakdown
        - ✅ Trained on CIFAKE dataset (100,000 images)
        """)

    st.markdown("---")
    st.markdown(
        "<div style='text-align: center'>"
        "<p>Built with ❤️ using PyTorch & Streamlit</p>"
        "</div>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()