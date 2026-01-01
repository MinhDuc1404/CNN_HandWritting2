import idx2numpy
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
import time
import os

# Paths
data_path = "Dataset/EMNIST"
model_save_path = "Models_custom"

# Load data
x_train = idx2numpy.convert_from_file(f"{data_path}/emnist-balanced-train-images-idx3-ubyte")
y_train = idx2numpy.convert_from_file(f"{data_path}/emnist-balanced-train-labels-idx1-ubyte")
x_test = idx2numpy.convert_from_file(f"{data_path}/emnist-balanced-test-images-idx3-ubyte")
y_test = idx2numpy.convert_from_file(f"{data_path}/emnist-balanced-test-labels-idx1-ubyte")

# Normalize and reshape images
x_train, x_test = x_train / 255.0, x_test / 255.0
x_train = np.array([np.rot90(np.fliplr(x)) for x in x_train]).reshape(-1, 28, 28, 1)
x_test = np.array([np.rot90(np.fliplr(x)) for x in x_test]).reshape(-1, 28, 28, 1)

# One-hot encoding for labels
num_classes = 47
y_train = to_categorical(y_train, num_classes)
y_test = to_categorical(y_test, num_classes)

# CNN Model
model = models.Sequential([
    layers.Conv2D(64, (3, 3), padding='same', activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),
    layers.BatchNormalization(),

    layers.Conv2D(128, (3, 3), padding='same' ,activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.BatchNormalization(),

    layers.Conv2D(256, (3, 3), padding='same' ,activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.BatchNormalization(),

    layers.Conv2D(512, (3, 3), padding='same' ,activation='relu'),
    layers.BatchNormalization(),

    layers.Flatten(),
    layers.Dense(512, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.BatchNormalization(),
    layers.Dense(num_classes, activation='softmax')
])

# Compile model
learning_rate = 0.0001
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Display model summary to show parameters of each layer
model.summary()

# Callbacks and model checkpointing
timestamp = int(time.time())
model_path = os.path.join(model_save_path, f"model_CNN_{timestamp}")
os.makedirs(model_path, exist_ok=True)

earlystopper = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, verbose=1)
tb_callback = tf.keras.callbacks.TensorBoard(log_dir=os.path.join(model_path, 'logs'), update_freq=1)
reduceLROnPlat = tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.9, patience=5, verbose=1)
checkpoint = tf.keras.callbacks.ModelCheckpoint(os.path.join(model_path, 'cp.keras'), monitor='val_loss', save_best_only=True)

# Train the model
H = model.fit(
    x_train, y_train,
    validation_data=(x_test, y_test),
    epochs=15,
    batch_size=64,
    callbacks=[earlystopper, tb_callback, reduceLROnPlat, checkpoint]
)

# Plot and save accuracy and loss graphs
def plot_and_save_history(history, model_path):
    # Accuracy plot
    plt.figure()
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.savefig(os.path.join(model_path, 'accuracy_plot.png'))
    plt.close()

    # Loss plot
    plt.figure()
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(os.path.join(model_path, 'loss_plot.png'))
    plt.close()

plot_and_save_history(H, model_path)

# Evaluate model
test_loss, test_accuracy = model.evaluate(x_test, y_test)
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# Save model
model.save('custom_character_recognition_model.h5')
