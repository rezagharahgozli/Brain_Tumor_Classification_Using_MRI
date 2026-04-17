import streamlit as st
import joblib
import numpy as np
from PIL import Image
import tensorflow as tf

model = joblib.load("models/model.pkl")

st.set_page_config(page_title="Brain Tumor Detection", layout="centered")
st.title("MRI Brain Tumor Classifier")
st.image("images/output.png", caption="MRI Image Example")

class_names = ["glioma", "meningioma", "notumor", "pituitary"]

uploaded_file = st.file_uploader("Upload MRI image", type=["jpg", "jpeg", "png"])

def preprocess_image(file):
    image = Image.open(file).convert("RGB")
    st.image(image, caption="Uploaded MRI", use_container_width=True)

    image = image.resize((128, 128))
    image = np.array(image, dtype=np.float32)
    image = image / 255.0
    image = np.expand_dims(image, axis=0)

    return image

if uploaded_file is not None:
    processed_image = preprocess_image(uploaded_file)

    if st.button("Check Result"):
        prediction = model.predict(processed_image)
        predicted_index = np.argmax(prediction, axis=1)[0]
        predicted_class = class_names[predicted_index]
        confidence = np.max(prediction) * 100

        st.subheader("Prediction Result")
        st.write(f"Predicted class: **{predicted_class}**")
        st.write(f"Confidence: **{confidence:.2f}%**")

        if predicted_class == "notumor":
            st.success("Result: No tumor detected")
        else:
            st.error("Result: Tumor detected")

        st.subheader("All Class Probabilities")
        for i, name in enumerate(class_names):
            st.write(f"{name}: {prediction[0][i] * 100:.2f}%")