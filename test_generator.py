import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Load model
model = tf.keras.models.load_model("G_final.keras")

# Parameters
LATENT_DIM = 100
NUM_CLASSES = 7

# Generate random noise
noise = tf.random.normal([NUM_CLASSES, LATENT_DIM])

# Labels (0–6)
labels = tf.convert_to_tensor(
    np.arange(0, NUM_CLASSES).reshape(-1, 1),
    dtype=tf.int32
)

# Generate images
generated_images = model([noise, labels], training=False)

# Show images
plt.figure(figsize=(10, 3))

for i in range(NUM_CLASSES):
    plt.subplot(1, NUM_CLASSES, i+1)
    img = (generated_images[i] + 1) / 2
    plt.imshow(img)
    plt.axis('off')

plt.show()