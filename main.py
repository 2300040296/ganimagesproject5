# =============================
# FAST cGAN CODE (OPTIMIZED)
# =============================

import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt

# =============================
# CONFIGURATION (FAST SETTINGS)
# =============================
IMG_SIZE = 64
CHANNELS = 3
LATENT_DIM = 100
NUM_CLASSES = 7
BATCH_SIZE = 32
EPOCHS = 5   # increase later

# =============================
# DATA LOADING
# =============================
DATASET_PATH = "dataset/"

datagen = ImageDataGenerator(rescale=1./127.5 - 1)

train_data = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

# =============================
# GENERATOR (LIGHTWEIGHT)
# =============================
def build_generator():
    noise = layers.Input(shape=(LATENT_DIM,))
    label = layers.Input(shape=(1,), dtype='int32')

    label_embedding = layers.Embedding(NUM_CLASSES, LATENT_DIM)(label)
    label_embedding = layers.Flatten()(label_embedding)

    model_input = layers.multiply([noise, label_embedding])

    x = layers.Dense(128 * 8 * 8)(model_input)
    x = layers.Reshape((8, 8, 128))(x)

    x = layers.Conv2DTranspose(128, 4, strides=2, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU()(x)

    x = layers.Conv2DTranspose(64, 4, strides=2, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU()(x)

    x = layers.Conv2DTranspose(32, 4, strides=2, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU()(x)

    output = layers.Conv2D(CHANNELS, 3, padding='same', activation='tanh')(x)

    return tf.keras.Model([noise, label], output)

# =============================
# DISCRIMINATOR (LIGHTWEIGHT)
# =============================
def build_discriminator():
    img = layers.Input(shape=(IMG_SIZE, IMG_SIZE, CHANNELS))

    x = layers.Conv2D(32, 4, strides=2, padding='same')(img)
    x = layers.LeakyReLU()(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Conv2D(64, 4, strides=2, padding='same')(x)
    x = layers.LeakyReLU()(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Conv2D(128, 4, strides=2, padding='same')(x)
    x = layers.LeakyReLU()(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Conv2D(256, 4, strides=2, padding='same')(x)
    x = layers.LeakyReLU()(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Flatten()(x)
    output = layers.Dense(1, activation='sigmoid')(x)

    return tf.keras.Model(img, output)

# =============================
# INITIALIZE
# =============================
generator = build_generator()
discriminator = build_discriminator()

# =============================
# OPTIMIZERS
# =============================
g_optimizer = tf.keras.optimizers.Adam(0.0002, beta_1=0.5)
d_optimizer = tf.keras.optimizers.Adam(0.0002, beta_1=0.5)

loss_fn = tf.keras.losses.BinaryCrossentropy()

# =============================
# TRAIN STEP
# =============================
def train_step(real_images, labels):
    batch_size = tf.shape(real_images)[0]

    noise = tf.random.normal([batch_size, LATENT_DIM])
    random_labels = tf.random.uniform((batch_size, 1), 0, NUM_CLASSES, dtype=tf.int32)

    # ---- Train Discriminator ----
    with tf.GradientTape() as d_tape:
        fake_images = generator([noise, random_labels], training=True)

        real_output = discriminator(real_images, training=True)
        fake_output = discriminator(fake_images, training=True)

        d_loss_real = loss_fn(tf.ones_like(real_output) * 0.9, real_output)
        d_loss_fake = loss_fn(tf.zeros_like(fake_output), fake_output)
        d_loss = d_loss_real + d_loss_fake

    grads = d_tape.gradient(d_loss, discriminator.trainable_variables)
    d_optimizer.apply_gradients(zip(grads, discriminator.trainable_variables))

    # ---- Train Generator ----
    noise = tf.random.normal([batch_size, LATENT_DIM])

    with tf.GradientTape() as g_tape:
        fake_images = generator([noise, random_labels], training=True)
        fake_output = discriminator(fake_images, training=True)
        g_loss = loss_fn(tf.ones_like(fake_output), fake_output)

    grads = g_tape.gradient(g_loss, generator.trainable_variables)
    g_optimizer.apply_gradients(zip(grads, generator.trainable_variables))

    return d_loss, g_loss

# =============================
# TRAIN LOOP
# =============================
def train(dataset, epochs):
    steps_per_epoch = dataset.samples // BATCH_SIZE

    print("Starting Training...")

    for epoch in range(epochs):
        for step in range(steps_per_epoch):
            real_images, labels = next(dataset)
            labels = np.argmax(labels, axis=1).reshape(-1, 1)

            d_loss, g_loss = train_step(real_images, labels)

        print(f"Epoch {epoch+1}/{epochs} | D Loss: {d_loss.numpy():.4f} | G Loss: {g_loss.numpy():.4f}")

        # Save images every 2 epochs
        if epoch % 2 == 0:
            generate_images(epoch)

    generator.save("G_final.keras")

# =============================
# IMAGE GENERATION
# =============================
def generate_images(epoch):
    noise = tf.random.normal([NUM_CLASSES, LATENT_DIM])

    labels = tf.convert_to_tensor(
        np.arange(0, NUM_CLASSES).reshape(-1, 1),
        dtype=tf.int32
    )

    generated = generator([noise, labels], training=False)

    plt.figure(figsize=(10, 3))

    for i in range(NUM_CLASSES):
        plt.subplot(1, NUM_CLASSES, i+1)
        img = (generated[i] + 1) / 2
        plt.imshow(img)
        plt.axis('off')

    plt.savefig(f"output_epoch_{epoch}.png")
    plt.close()

# =============================
# RUN
# =============================
train(train_data, EPOCHS)