
import streamlit as st
import numpy as np
import h5py
import joblib

st.set_page_config(
    page_title="Landslide Image Explorer",
    page_icon="🌍",
    layout="centered"
)

st.title("🌍 Landslide Image Explorer")

st.write(
    "Upload a Landslide4Sense satellite image "
    "to explore its similarity to previously identified clusters."
)

@st.cache_resource
def load_model():
    return joblib.load(
        "saved_model/landslide_kmeans_model.joblib"
    )

def extract_features(uploaded_file):

    with h5py.File(uploaded_file, "r") as f:
        image = f["img"][:]

    if image.shape != (128, 128, 14):
        raise ValueError(
            "Expected an image with dimensions 128 × 128 × 14."
        )

    features = []

    for band in range(image.shape[-1]):

        band_data = image[:, :, band]
        valid = np.isfinite(band_data)

        if valid.any():
            features.extend([
                np.mean(band_data[valid]),
                np.std(band_data[valid])
            ])
        else:
            features.extend([np.nan, np.nan])

    return np.array(features).reshape(1, -1)

uploaded_file = st.file_uploader(
    "Choose a Landslide4Sense HDF5 image",
    type=["h5"]
)

if uploaded_file is not None:

    if st.button("Analyze Image"):

        try:
            model = load_model()

            features = extract_features(uploaded_file)

            features = model["imputer"].transform(features)
            features = model["scaler"].transform(features)

            cluster = model["kmeans"].predict(features)[0]

            st.success("Analysis completed!")

            st.subheader("Clustering Result")

            st.metric(
                "Assigned Cluster",
                f"Cluster {cluster}"
            )

            st.info(
                "This image has been assigned to a group "
                "of satellite images with similar extracted "
                "spectral and terrain characteristics."
            )

            st.warning(
                "Cluster assignment is not a direct landslide "
                "prediction or an engineering safety assessment."
            )

        except Exception as e:
            st.error(f"Unable to process image: {e}")

st.divider()

st.caption(
    "Developed using Landslide4Sense data and K-Means clustering. "
    "Research and educational demonstration only."
)
