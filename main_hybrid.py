import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import classification_report, confusion_matrix
from skimage.feature import local_binary_pattern

from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)

from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input

# =========================================================
# CONFIG
# =========================================================

IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 30

base_dir = 'D:/adi/SKRIPSI/train_cnn/data gambar'

train_dir = os.path.join(base_dir, 'train')
val_dir   = os.path.join(base_dir, 'validation')
test_dir  = os.path.join(base_dir, 'test')

# =========================================================
# CLASS NAMES
# =========================================================

classes = sorted([
    c for c in os.listdir(train_dir)
    if os.path.isdir(os.path.join(train_dir, c))
])

n_classes = len(classes)

print('Classes:', classes)
print('Total Classes:', n_classes)

# =========================================================
# CREATE DATAFRAME
# =========================================================

def create_df(folder_path):
    data = []

    for class_name in classes:
        class_path = os.path.join(folder_path, class_name)

        for file_name in os.listdir(class_path):
            file_path = os.path.join(class_path, file_name)
            data.append([file_path, class_name])

    return pd.DataFrame(data, columns=['file_path', 'label'])

train_df = create_df(train_dir)
val_df   = create_df(val_dir)
test_df  = create_df(test_dir)

print('Train:', len(train_df))
print('Validation:', len(val_df))
print('Test:', len(test_df))

# =========================================================
# LABEL ENCODING
# =========================================================

label_to_index = {label: idx for idx, label in enumerate(classes)}

# =========================================================
# LBP FUNCTION
# =========================================================

RADIUS = 1
N_POINTS = 8 * RADIUS

def extract_lbp(image):

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    lbp = local_binary_pattern(
        gray,
        N_POINTS,
        RADIUS,
        method='uniform'
    )

    lbp = lbp.astype('float32')

    lbp = cv2.normalize(
        lbp,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    lbp = np.stack([lbp] * 3, axis=-1)

    return lbp

# =========================================================
# DATA GENERATOR
# =========================================================

class HybridDataGenerator(tf.keras.utils.Sequence):

    def __init__(self, df, batch_size=16, shuffle=True):

        self.df = df.reset_index(drop=True)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.indices = np.arange(len(self.df))

        self.on_epoch_end()

    def __len__(self):

        return int(np.ceil(len(self.df) / self.batch_size))

    def on_epoch_end(self):

        if self.shuffle:
            np.random.shuffle(self.indices)

    def __getitem__(self, index):

        batch_indices = self.indices[
            index * self.batch_size:(index + 1) * self.batch_size
        ]

        rgb_images = []
        lbp_images = []
        labels = []

        for idx in batch_indices:

            row = self.df.iloc[idx]

            image = cv2.imread(row['file_path'])

            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            image = cv2.resize(
                image,
                (IMG_SIZE, IMG_SIZE)
            )

            # =================================================
            # RGB BRANCH
            # =================================================

            rgb = preprocess_input(
                image.astype('float32')
            )

            # =================================================
            # LBP BRANCH
            # =================================================

            lbp = extract_lbp(image)

            lbp = preprocess_input(
                lbp.astype('float32')
            )

            # =================================================
            # LABEL
            # =================================================

            label_idx = label_to_index[row['label']]

            label = tf.keras.utils.to_categorical(
                label_idx,
                n_classes
            )

            rgb_images.append(rgb)
            lbp_images.append(lbp)
            labels.append(label)

        return (
            {
                'rgb_input': np.array(rgb_images),
                'lbp_input': np.array(lbp_images)
            },
            np.array(labels)
        )

# =========================================================
# GENERATOR
# =========================================================

train_gen = HybridDataGenerator(
    train_df,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_gen = HybridDataGenerator(
    val_df,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_gen = HybridDataGenerator(
    test_df,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# =========================================================
# RGB INPUT BRANCH
# =========================================================

rgb_input = layers.Input(
    shape=(IMG_SIZE, IMG_SIZE, 3),
    name='rgb_input'
)

base_model_rgb = EfficientNetB0(
    include_top=False,
    weights='imagenet',
    input_tensor=rgb_input
)

base_model_rgb.trainable = False

rgb_features = base_model_rgb.output

rgb_features = layers.GlobalAveragePooling2D()(
    rgb_features
)

# =========================================================
# LBP INPUT BRANCH
# =========================================================

lbp_input = layers.Input(
    shape=(IMG_SIZE, IMG_SIZE, 3),
    name='lbp_input'
)

base_model_lbp = EfficientNetB0(
    include_top=False,
    weights='imagenet',
    input_tensor=lbp_input
)

base_model_lbp.trainable = False

lbp_features = base_model_lbp.output

lbp_features = layers.GlobalAveragePooling2D()(
    lbp_features
)

# =========================================================
# CONCATENATE
# =========================================================

combined = layers.Concatenate()([
    rgb_features,
    lbp_features
])

combined = layers.BatchNormalization()(combined)

combined = layers.Dense(
    512,
    activation='relu'
)(combined)

combined = layers.Dropout(0.4)(combined)

combined = layers.Dense(
    256,
    activation='relu'
)(combined)

combined = layers.Dropout(0.3)(combined)

output = layers.Dense(
    n_classes,
    activation='softmax'
)(combined)

# =========================================================
# MODEL
# =========================================================

model = Model(
    inputs=[rgb_input, lbp_input],
    outputs=output
)

model.summary()

# =========================================================
# COMPILE
# =========================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# =========================================================
# CALLBACKS
# =========================================================

callbacks = [

    ModelCheckpoint(
        'MyHybridModel.keras',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    ),

    EarlyStopping(
        monitor='val_accuracy',
        patience=8,
        restore_best_weights=True,
        verbose=1
    ),

    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )
]

# =========================================================
# TRAINING STAGE 1
# =========================================================

history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    callbacks=callbacks
)

# =========================================================
# FINE TUNING
# =========================================================

base_model_rgb.trainable = True
base_model_lbp.trainable = True

for layer in base_model_rgb.layers[:-30]:
    layer.trainable = False

for layer in base_model_lbp.layers[:-30]:
    layer.trainable = False

# =========================================================
# RECOMPILE
# =========================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# =========================================================
# TRAINING STAGE 2
# =========================================================

history_finetune = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=15,
    callbacks=callbacks
)

# =========================================================
# EVALUATION
# =========================================================

loss, acc = model.evaluate(test_gen)

print('\nTest Accuracy:', acc)

# =========================================================
# PREDICTION
# =========================================================

predictions = model.predict(test_gen)

predicted_labels = np.argmax(
    predictions,
    axis=1
)

true_labels = []

for row in test_df.itertuples():

    true_labels.append(
        label_to_index[row.label]
    )

# =========================================================
# CLASSIFICATION REPORT
# =========================================================

print('\nClassification Report:\n')

print(
    classification_report(
        true_labels,
        predicted_labels,
        target_names=classes
    )
)

# =========================================================
# CONFUSION MATRIX
# =========================================================

cm = confusion_matrix(
    true_labels,
    predicted_labels
)

plt.figure(figsize=(16, 14))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=classes,
    yticklabels=classes
)

plt.xlabel('Predicted')
plt.ylabel('True')

plt.title('Confusion Matrix')

plt.tight_layout()

plt.show()