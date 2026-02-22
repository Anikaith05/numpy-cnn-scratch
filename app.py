import streamlit as st
import numpy as np
import pickle
import cv2
from cnn_model import Conv3x3, MaxPool2, Softmax

st.set_page_config(page_title="NumPy CNN Classifier")

st.markdown("""
    <style>
        header {visibility: hidden;}
        footer {visibility: hidden;}
        .block-container {
            padding-top: 2rem;
        }
    </style>
""", unsafe_allow_html=True)

if st.button("Rerun ⟳"):
    st.rerun()

st.title("Custom CNN Digit Classifier")


@st.cache_resource
def load_model():
    with open('model.pkl', 'rb') as f:
        data = pickle.load(f)

    conv = Conv3x3(8)
    conv.filters = data["conv_filters"]

    pool = MaxPool2()

    softmax = Softmax(3 * 3 * 8, 10)
    softmax.weights = data["softmax_weights"]
    softmax.biases = data["softmax_biases"]

    return conv, pool, softmax


try:
    conv, pool, softmax = load_model()
    st.success("Model loaded successfully")
except FileNotFoundError:
    st.error("Model file not found")
    st.stop()


def predict(image):
    out = conv.forward(image)
    out = pool.forward(out)
    out = softmax.forward(out)
    return out


uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)

    st.image(image, caption='Uploaded Image', width=150)

    img_resized = cv2.resize(image, (8, 8))

    img_normalized = (img_resized / 255.0) - 0.5

    if st.button("Predict"):
        probs = predict(img_normalized)
        prediction = np.argmax(probs)

        st.subheader(f"Prediction: {prediction}")
        st.bar_chart(probs)