import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import time
import cv2
import numpy as np
import os

# Tải và chuẩn bị dữ liệu MNIST
mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Paths
model_save_path = "Models_digit"

# Chuẩn hóa giá trị pixel về [0, 1]
x_train, x_test = x_train / 255.0, x_test / 255.0

# Thêm một chiều để biến thành input dạng (28, 28, 1) cho CNN
x_train = x_train.reshape(x_train.shape[0], 28, 28, 1)
x_test = x_test.reshape(x_test.shape[0], 28, 28, 1)

# Tăng cường dữ liệu (Data Augmentation)
datagen = ImageDataGenerator(
    rotation_range=10,
    zoom_range=0.1,
    width_shift_range=0.1,
    height_shift_range=0.1
)

# Xây dựng mô hình CNN với Batch Normalization và Dropout
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    
    layers.Flatten(),
    layers.Dropout(0.5),
    layers.Dense(256, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')  # Softmax để phân loại
])

# Compile mô hình
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.summary()
# Callbacks and model checkpointing
timestamp = int(time.time())
model_path = os.path.join(model_save_path, f"model_digit_{timestamp}")
os.makedirs(model_path, exist_ok=True)

earlystopper = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, verbose=1)
tb_callback = tf.keras.callbacks.TensorBoard(log_dir=os.path.join(model_path, 'logs'), update_freq=1)
reduceLROnPlat = tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.9, patience=5, verbose=1)
checkpoint = tf.keras.callbacks.ModelCheckpoint(os.path.join(model_path, 'cp.keras'), monitor='val_loss', save_best_only=True)
# Huấn luyện mô hình với dữ liệu tăng cường
H = model.fit(datagen.flow(x_train, y_train, batch_size=32), 
          epochs=15, validation_data=(x_test, y_test),
          callbacks=[earlystopper, tb_callback, reduceLROnPlat, checkpoint])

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
model.save('custom_digits_recognition_model.h5')
