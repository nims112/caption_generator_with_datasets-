"""
Combined App: AI Generated Image Detector + Caption Generator
- Detects if image is AI-generated or real
- Generates a caption for the image
"""

import os
import json
import torch
import torch.nn as nn
import streamlit as st
from PIL import Image
from torchvision import transforms, models
from transformers import BlipProcessor, BlipForConditionalGeneration

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="AI Generated Image Detector and Caption Generator",
    page_icon="🤖",
    layout="centered"
)

# ─────────────────────────────────────────────
# LOAD CSS
# ─────────────────────────────────────────────
def load_css(path: str):
    with open(path, 'r') as f:
        css = f.read()
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

load_css("static/style.css")

# ─────────────────────────────────────────────
# PATHS & SETTINGS
# ─────────────────────────────────────────────
DETECTOR_MODEL_PATH = 'outputs/best_model.pth'
CLASS_INDICES_PATH  = 'outputs/class_indices.json'
CAPTION_MODEL_PATH  = 'Salesforce/blip-image-captioning-base'
CAPTION_FALLBACK    = "Salesforce/blip-image-captioning-base"
IMG_SIZE            = 224
AI_THRESHOLD        = 0.80
DEVICE              = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

BEAM_OPTIONS = {
    "Greedy (fastest)" : {"num_beams": 1},
    "Beam search x3"   : {"num_beams": 3},
    "Beam search x5"   : {"num_beams": 5, "early_stopping": True},
    "Nucleus sampling" : {"do_sample": True, "top_p": 0.9, "temperature": 0.8},
}

# ─────────────────────────────────────────────
# DETECTOR MODEL
# ─────────────────────────────────────────────
def build_detector(num_classes: int) -> nn.Module:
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
def load_detector():
    try:
        with open(CLASS_INDICES_PATH, 'r') as f:
            class_to_idx = json.load(f)
        idx_to_class = {v: k for k, v in class_to_idx.items()}
        model = build_detector(len(class_to_idx))
        state_dict = torch.load(DETECTOR_MODEL_PATH, map_location=DEVICE)
        model.load_state_dict(state_dict)
        model.to(DEVICE)
        model.eval()
        return model, idx_to_class, class_to_idx
    except Exception as e:
        st.error(f"Detector model error: {e}")
        return None, None, None


# ─────────────────────────────────────────────
# CAPTION MODEL
# ─────────────────────────────────────────────
@st.cache_resource
def load_captioner():
    try:
        source    = CAPTION_MODEL_PATH if os.path.isdir(CAPTION_MODEL_PATH) else CAPTION_FALLBACK
        processor = BlipProcessor.from_pretrained(source)
        raw_model = BlipForConditionalGeneration.from_pretrained(source)
        model     = raw_model.to(DEVICE)   #type: ignore
        model.eval()
        return processor, model
    except Exception as e:
        st.error(f"Caption model error: {e}")
        return None, None


# ─────────────────────────────────────────────
# INFERENCE
# ─────────────────────────────────────────────
val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])


def detect_image(model, image, idx_to_class, class_to_idx):
    img    = image.convert('RGB')
    tensor = val_transform(img).unsqueeze(0).to(DEVICE)  # type: ignore

    with torch.no_grad():
        outputs = model(tensor)
        probs   = torch.softmax(outputs, dim=1)[0]

    probs_dict = {
        idx_to_class[i]: float(probs[i].item() * 100)
        for i in range(len(idx_to_class))
    }

    ai_index = class_to_idx.get('fake',
               class_to_idx.get('ai',
               class_to_idx.get('AI', None)))

    if ai_index is not None:
        if probs[ai_index].item() >= AI_THRESHOLD:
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


def generate_caption(processor, model, image):
    img    = image.convert('RGB')
    inputs = processor(img, return_tensors="pt").to(DEVICE)
    params = BEAM_OPTIONS["Beam search x3"]

    with torch.no_grad():
        output = model.generate(**inputs, max_length=60, **params)

    caption = processor.decode(output[0], skip_special_tokens=True)
    return caption


# ─────────────────────────────────────────────
# UI HELPERS
# ─────────────────────────────────────────────
def confidence_tag(confidence: float) -> str:
    if confidence >= 90:
        return "🎯 Very High Confidence"
    elif confidence >= 70:
        return "✅ High Confidence"
    else:
        return "⚠️ Moderate Confidence"


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():

    # ── Header ──
    st.markdown("""
    <div class="app-header">
        <h1>🤖 AI Generated Image Detector &amp; Caption Generator</h1>
        <p>Upload any image — find out if it's AI-generated and get an automatic caption.</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Load models ──
    with st.spinner("Loading models, please wait..."):
        det_model, idx_to_class, class_to_idx = load_detector()
        cap_processor, cap_model              = load_captioner()

    if det_model is None or cap_processor is None:
        st.stop()

    # ── Upload ──
    st.markdown('<div class="upload-label">📤 Upload Image</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "", type=['jpg', 'jpeg', 'png'],
        help="Supported formats: JPG, JPEG, PNG"
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)

        # ── Show image ──
        st.markdown('<div class="img-label">Uploaded Image</div>', unsafe_allow_html=True)
        st.image(image, use_column_width=True)
        st.markdown("<hr>", unsafe_allow_html=True)

        col1, col2 = st.columns(2, gap="medium")

        # ── Detection column ──
        with col1:
            with st.spinner("Analyzing..."):
                predicted_class, confidence, _ = detect_image(
                    det_model, image, idx_to_class, class_to_idx
                )
            is_ai     = predicted_class.lower() in ['fake', 'ai']
            verdict   = '<div class="verdict-ai">🤖 AI-Generated Image</div>' if is_ai \
                        else '<div class="verdict-real">📷 Real Photograph</div>'
            bar_width = f"{confidence:.1f}%"
            tag       = confidence_tag(confidence)

            st.markdown(f"""
            <div class="result-card">
                <h4>🔍 Detection Result</h4>
                {verdict}
                <div class="conf-label">Confidence Score</div>
                <div class="conf-value">{confidence:.1f}%</div>
                <div class="conf-bar-bg">
                    <div class="conf-bar-fill" style="width:{bar_width}"></div>
                </div>
                <span class="conf-tag">{tag}</span>
            </div>
            """, unsafe_allow_html=True)

        # ── Caption column ──
        with col2:
            with st.spinner("Generating caption..."):
                caption = generate_caption(cap_processor, cap_model, image)

            st.markdown(f"""
            <div class="result-card">
                <h4>📝 Generated Caption</h4>
                <div class="caption-box">"{caption}"</div>
            </div>
            """, unsafe_allow_html=True)

    else:
        # ── About section ──
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="upload-label">ℹ️ About This App</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="about-card">
            <h4>🤖 AI Image Detector</h4>
            <p>MobileNetV2 fine-tuned on the CIFAKE dataset. Classifies images as
            AI-generated or real photographs using threshold-based confidence scoring.</p>
        </div>
        <div class="about-card">
            <h4>📝 Image Caption Generator</h4>
            <p>BLIP model fine-tuned on Flickr8k. Generates natural language
            descriptions of any uploaded image automatically.</p>
        </div>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()