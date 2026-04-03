
import streamlit as st
import tensorflow as tf
import numpy as np

model = tf.keras.models.load_model("G_epoch_50.keras")

st.title("Defect Image Generator")

class_id = st.selectbox("Select Class", list(range(7)))
num_images = st.slider("Number of Images", 1, 10)

if st.button("Generate"):
    noise = np.random.normal(0, 1, (num_images, 100))
    labels = np.array([class_id]*num_images).reshape(-1,1)

    images = model.predict([noise, labels])

    for img in images:
        img = (img + 1)/2
        st.image(img)
