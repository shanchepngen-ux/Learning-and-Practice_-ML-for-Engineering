
import streamlit as st
import numpy as np
import pandas as pd
import joblib

from PIL import Image
from scipy.ndimage import sobel

st.set_page_config(
    page_title="Mining and Landslide Image Clustering",
    page_icon="🌍"
)

st.title("Mining and Landslide Image Clustering")

st.write(
    "Upload a satellite image or a mining-site photograph "
    "to explore its visual similarity to images in the "
    "corresponding reference dataset."
)


def extract_jpeg_features(image):
    image = image.convert("RGB").resize((128, 128))
    rgb = np.asarray(image, dtype=np.float32) / 255.0

    features = []

    for channel in range(3):
        channel_data = rgb[:, :, channel]
        features.extend([
            np.mean(channel_data),
            np.std(channel_data)
        ])

    gray = np.mean(rgb, axis=2)

    features.extend([
        np.mean(gray),
        np.std(gray)
    ])

    gx = sobel(gray, axis=1)
    gy = sobel(gray, axis=0)

    magnitude = np.sqrt(gx**2 + gy**2)

    features.extend([
        np.mean(magnitude),
        np.mean(magnitude > 0.1)
    ])

    return np.array(features).reshape(1, -1)


image_type = st.selectbox(
    "Select image category",
    ["Satellite imagery", "Mining-site photograph"]
)

uploaded_file = st.file_uploader(
    "Upload a JPEG image",
    type=["jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded image",
        use_container_width=True
    )

    if st.button("Analyse image"):

        if image_type == "Satellite imagery":
            model_path = (
                "saved_models/satellite_cluster_model.joblib"
            )
        else:
            model_path = (
                "saved_models/mining_site_cluster_model.joblib"
            )

        try:
            model = joblib.load(model_path)

            features = extract_jpeg_features(image)

            feature_df = pd.DataFrame(
                features,
                columns=model["feature_columns"]
            )

            processed = model["imputer"].transform(feature_df)
            processed = model["scaler"].transform(processed)

            cluster = model["kmeans"].predict(processed)[0]

            st.success(
                f"Image assigned to Cluster {cluster}"
            )

            st.write(
                f"Model: {model['model_name']}"
            )

            st.info(
                "The cluster represents visual similarity "
                "to images in the selected reference dataset. "
                "It is not a confirmed landslide prediction, "
                "shaft-failure prediction or safety certification."
            )

        except FileNotFoundError:
            st.error(
                "The selected model has not been trained "
                "or its model file is missing."
            )

        except Exception as error:
            st.error(f"Image analysis failed: {error}")

