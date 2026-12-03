
import streamlit as st
import joblib
import numpy as np
from PIL import Image

st.title("Landslide Image Clustering")

uploaded_file = st.file_uploader(
    "Upload a satellite image",
    type=["jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded image",
             use_container_width=True)

    features = extract_jpeg_features(uploaded_file)

    model = joblib.load("landslide_jpeg_model.joblib")

    features_imputed = model["imputer"].transform(features)
    features_scaled = model["scaler"].transform(features_imputed)

    cluster = model["kmeans"].predict(features_scaled)[0]

    st.success(f"Image assigned to Cluster {cluster}")

    st.warning(
        "This is an image-clustering result, not a confirmed "
        "landslide prediction or geotechnical risk assessment."
    )
