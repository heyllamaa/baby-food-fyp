import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps

st.set_page_config(
    page_title="Baby Food Texture Classification",
    page_icon="🥣",
    layout="centered"
)

@st.cache_resource
def load_brain():
    return tf.keras.models.load_model('exp_c_80_20.keras')

model = load_brain()

CLASS_NAMES = ['Puree', 'Mashed', 'Solid', 'Unknown']

TEXTURE_INFO = {
    'Puree': {
        'label': 'Smooth Puree',
        'age_group': '4 – 6 Months (Stage 1: Early Weaning)',
        'min_age': 4,
        'description': 'Smooth, uniform, and liquid-like consistency with no lumps or chunks.',
        'safety_tip': 'Safe for beginners transitioning from milk. Requires minimal tongue control and no chewing.'
    },
    'Mashed': {
        'label': 'Mashed / Lumpy Texture',
        'age_group': '6 – 9 Months (Stage 2: Developing Chewing)',
        'min_age': 6,
        'description': 'Soft, fork-mashed consistency containing small, easily dissolvable soft lumps.',
        'safety_tip': 'Helps infants practice side-to-side tongue movement and gum mashing. Ensure lumps are soft enough to squish between fingers.'
    },
    'Solid': {
        'label': 'Solid / Minced Finger Food',
        'age_group': '9 – 12+ Months (Stage 3: Advanced Chewing)',
        'min_age': 9,
        'description': 'Firm, bite-sized pieces or chopped textures requiring active chewing.',
        'safety_tip': 'CHOKING HAZARD for infants under 9 months. Serve only to babies who can sit upright unassisted and chew well.'
    }
}

def preprocess_image(image: Image.Image) -> np.ndarray:
    image = ImageOps.exif_transpose(image)
    image = image.convert('RGB').resize((224, 224))
    img_array = np.array(image, dtype=np.float32)
    return np.expand_dims(img_array, axis=0)

st.title("🥣 Baby Food Texture Classification")
st.caption("Age Suitability Assessment System Powered by MobileNetV2")

st.markdown(
    "Upload or capture a clear photo of prepared baby food to classify its texture "
    "and verify whether it is safe for your baby's feeding stage."
)

selected_age = st.selectbox(
    "Select your baby's current age group (optional safety check):",
    ["Not specified", "4 – 6 Months", "6 – 9 Months", "9 – 12+ Months"]
)

tab_upload, tab_camera = st.tabs(["📁 Upload Photo", "📷 Take Photo"])

uploaded_image = None
with tab_upload:
    file_input = st.file_uploader(
        "Choose a baby food image (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"]
    )
    if file_input is not None:
        uploaded_image = Image.open(file_input)

with tab_camera:
    camera_input = st.camera_input("Capture baby food photo")
    if camera_input is not None:
        uploaded_image = Image.open(camera_input)

if uploaded_image is not None:
    st.image(uploaded_image, caption="Input Image", use_container_width=True)

    with st.spinner("Analyzing food texture..."):
        processed_batch = preprocess_image(uploaded_image)
        predictions = model.predict(processed_batch, verbose=0)[0]
        predicted_idx = int(np.argmax(predictions))
        predicted_class = CLASS_NAMES[predicted_idx]
        confidence = float(predictions[predicted_idx]) * 100

    st.divider()

    if predicted_class == 'Unknown':
        st.warning("⚠️ **Unrecognized Image (Unknown Class)**")
        st.write(
            f"The model is **{confidence:.2f}%** confident that this image does not show "
            "a clear baby food texture. Please upload a closer, well-lit photo of the meal."
        )
    else:
        info = TEXTURE_INFO[predicted_class]

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Detected Texture", info['label'])
        with col2:
            st.metric("Model Confidence", f"{confidence:.2f}%")

        st.success(f"**Recommended Age Suitability:** {info['age_group']}")

        if selected_age != "Not specified":
            age_map = {"4 – 6 Months": 4, "6 – 9 Months": 6, "9 – 12+ Months": 9}
            baby_age = age_map[selected_age]

            if baby_age < info['min_age']:
                st.error(
                    f"🚨 **Choking Risk Alert:** This **{info['label']}** texture is too advanced "
                    f"for a **{selected_age}** infant. Blend or mash further before feeding."
                )
            else:
                st.info(
                    f"✅ **Age Match Confirmed:** This **{info['label']}** texture is appropriate "
                    f"for a **{selected_age}** infant."
                )

        st.markdown(f"**Texture Profile:** {info['description']}")
        st.markdown(f"**Feeding Guidance:** {info['safety_tip']}")

    st.subheader("Class Probability Breakdown")
    for idx, class_label in enumerate(CLASS_NAMES):
        prob = float(predictions[idx])
        st.write(f"**{class_label}:** {prob * 100:.2f}%")
        st.progress(min(max(prob, 0.0), 1.0))
