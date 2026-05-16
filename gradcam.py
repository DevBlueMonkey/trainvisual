import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input

# =========================================================
# CONFIG
# =========================================================

IMG_SIZE = 224

classes = [
    'alpukat',
    'apel',
    'belimbing',
    'durian',
    'duwet',
    'jambu monyet',
    'jeruk',
    'kedondong',
    'kesemek',
    'lemon',
    'lontar',
    'mangga',
    'manggis',
    'markisa',
    'melon',
    'nanas',
    'pepaya',
    'semangka',
    'sirsak',
    'srikaya'
]

# =========================================================
# LOAD MODEL
# =========================================================

model = load_model('MyHybridModel.keras')

# =========================================================
# LOAD IMAGE
# =========================================================

image_path = 'test.jpg'   # ganti dengan gambar kamu

image = cv2.imread(image_path)

if image is None:
    raise ValueError(f"Gambar tidak ditemukan: {image_path}")

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

original_image = image.copy()

image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

# =========================================================
# PREPROCESS
# =========================================================

input_image = preprocess_input(image.astype('float32'))
input_image = np.expand_dims(input_image, axis=0)

# =========================================================
# LAST CONV LAYER
# =========================================================

# cek nama layer:
# for layer in model.layers:
#     print(layer.name)

last_conv_layer_name = 'top_conv'

# =========================================================
# CREATE GRADCAM MODEL
# =========================================================

grad_model = tf.keras.models.Model(
    inputs=model.inputs,
    outputs=[
        model.get_layer(last_conv_layer_name).output,
        model.output
    ]
)

# =========================================================
# COMPUTE GRADIENTS
# =========================================================

with tf.GradientTape() as tape:

    conv_outputs, predictions = grad_model(
        {
            'rgb_input': input_image,
            'lbp_input': input_image
        }
    )

    predicted_class = tf.argmax(predictions[0])

    loss = predictions[:, predicted_class]

# =========================================================
# COMPUTE GRADIENT
# =========================================================

grads = tape.gradient(loss, conv_outputs)

pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

conv_outputs = conv_outputs[0]

# =========================================================
# HEATMAP
# =========================================================

heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]

heatmap = tf.squeeze(heatmap)

heatmap = np.maximum(heatmap, 0)

heatmap /= np.max(heatmap) + 1e-8

# =========================================================
# RESIZE HEATMAP
# =========================================================

heatmap = cv2.resize(
    heatmap.numpy(),
    (IMG_SIZE, IMG_SIZE)
)

heatmap = np.uint8(255 * heatmap)

heatmap = cv2.applyColorMap(
    heatmap,
    cv2.COLORMAP_JET
)

heatmap = cv2.cvtColor(
    heatmap,
    cv2.COLOR_BGR2RGB
)

# =========================================================
# OVERLAY
# =========================================================

superimposed_img = heatmap * 0.4 + image

superimposed_img = np.clip(
    superimposed_img,
    0,
    255
).astype('uint8')

# =========================================================
# PREDICTION
# =========================================================

predicted_label = classes[predicted_class]

confidence = np.max(predictions)

print(f'Prediction : {predicted_label}')
print(f'Confidence : {confidence:.4f}')

# =========================================================
# VISUALIZATION
# =========================================================

plt.figure(figsize=(14, 6))

# ORIGINAL IMAGE
plt.subplot(1, 2, 1)

plt.imshow(original_image)

plt.title('Original Image')

plt.axis('off')

# GRADCAM
plt.subplot(1, 2, 2)

plt.imshow(superimposed_img)

plt.title(
    f'GradCAM\n{predicted_label} ({confidence:.2%})'
)

plt.axis('off')

plt.tight_layout()

plt.show()