import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt
import cv2
import os

# Tải mô hình đã huấn luyện
model = load_model('Models_VGG16/model_VGG16_1731495721/cp.keras')

# Định nghĩa các nhãn cho các ký tự
characters = {0: '0', 1: '1', 2: '2', 3: '3', 4: '4', 5: '5', 6: '6', 7: '7', 8: '8', 9: '9', 10: 'A', 11: 'B',
 12: 'C', 13: 'D', 14: 'E', 15: 'F', 16: 'G', 17: 'H', 18: 'I', 19: 'J', 20: 'K', 21: 'L', 22: 'M', 23: 'N',
 24: 'O', 25: 'P', 26: 'Q', 27: 'R', 28: 'S', 29: 'T', 30: 'U', 31: 'V', 32: 'W', 33: 'X', 34: 'Y', 35: 'Z',
 36: 'a', 37: 'b', 38: 'd', 39: 'e', 40: 'f', 41: 'g', 42: 'h', 43: 'n', 44: 'q', 45: 'r', 46: 't'}

def preprocess_image(img):
    # Đổi kích thước về 28x28
    img = cv2.resize(img, (28, 28))
    # plt.imshow(img, cmap='gray')
    # plt.title("Image After Resizing")
    # plt.show()
    img = img.astype('float32') / 255.0  # Chuẩn hóa giá trị pixel
    img = np.expand_dims(img, axis=-1)  # Thêm chiều kênh
    img = np.expand_dims(img, axis=0)  # Thêm chiều batch
    return img

def predict_character(img):
    img = preprocess_image(img)  # Tiền xử lý ảnh
    predictions = model.predict(img)  # Dự đoán
    predicted_index = np.argmax(predictions, axis=-1)  # Lấy chỉ số có xác suất cao nhất
    predicted_character = characters[predicted_index[0]]  # Lấy ký tự tương ứng
    return predicted_character, np.max(predictions, axis=-1)

def detect_and_predict_characters(img_path):
    # Đọc ảnh gốc
    img = cv2.imread(img_path)
    w_img = img.shape[1]
    h_img = img.shape[0]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # Chuyển sang xám
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)  # Ngưỡng nhị phân
    cv2.imwrite('binary.jpg', thresh)  # Lưu ảnh có chứa ký tự dự đoán

    # Tìm kiếm các đường viền (contours)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Sắp xếp các contours theo tọa độ từ trên xuống dưới và từ trái qua phải
    contours = sorted(contours, key=lambda c: (cv2.boundingRect(c)[1], cv2.boundingRect(c)[0]))
    
    results = []
    padding = 0
    char_imgs_to_display = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)  # Lấy tọa độ của hình chữ nhật bao quanh
        if w >= 10 and h >= 10:  # Chỉ lấy các ký tự có kích thước đủ lớn
            # Cắt ký tự từ ảnh gốc
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = min(img.shape[1], x + w + padding) - x
            h = min(img.shape[0], y + h + padding) - y

            char_img = thresh[y:y + h, x:x + w]
            # Create a white background larger than the cropped region
            if char_img.ndim == 3:
                char_img_new = np.ones((int(h*1.75), int(w*1.75), 3), dtype=np.uint8) * 255  # White background
            else:
                char_img_new = np.zeros((int(h*1.75), int(w*1.75)), dtype=np.uint8)  # White background

            # Calculate the position to center the cropped image on the white background
            x_offset = (char_img_new.shape[1] - w) // 2
            y_offset = (char_img_new.shape[0] - h) // 2

            # Đưa phần ảnh cắt vào giữa phần ảnh trắng đã được tạo trước 
            char_img_new[y_offset:y_offset + h, x_offset:x_offset + w] = char_img
            char_imgs_to_display.append(char_img_new)
            predicted_character, conf = predict_character(char_img_new)  # Dự đoán ký tự
            results.append((predicted_character, (x, y, w, h), conf[0]))  # Lưu ký tự và tọa độ
              # Hiển thị ký tự dự đoán lên ảnh
            cv2.putText(img, predicted_character, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
            
            # Vẽ hình chữ nhật quanh ký tự
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)  # Vẽ hình chữ nhật

    # Lưu ảnh kết quả
    output_path = 'detected_characters.png'
    cv2.imwrite(output_path, img)  # Lưu ảnh có chứa ký tự dự đoán
    print(f"Kết quả đã được lưu tại: {output_path}")

    return results, char_imgs_to_display

    

if __name__ == "__main__":
    # Đường dẫn tới ảnh cần dự đoán
    img_path = './images/toan.png'  # Thay đổi đường dẫn này
    predictions, char_imgs_to_display = detect_and_predict_characters(img_path)
    
    # In ra các ký tự dự đoán và tọa độ của chúng
    for predicted_character, (x, y, w, h), conf in predictions:
        print(f'Dự đoán: {predicted_character}, Tọa độ: ({x}, {y}, {w}, {h}), Conf: {conf}')
    
    num_imgs = len(char_imgs_to_display)
    rows = 5  # Calculate the number of rows needed
    cols = (num_imgs + rows - 1) // rows
    plt.figure(figsize=(10 + (num_imgs//2), 8 +(num_imgs//2)))  # Adjust the figure size
    # Show each extracted region in a new subplot
    for i, (region,predict) in enumerate(zip(char_imgs_to_display,predictions)):
        plt.subplot(rows, cols, i + 1)
        region = cv2.resize(region, (28, 28))
        plt.imshow(region.astype(np.uint8), cmap='gray')
        plt.axis('off')
        plt.title(f"Predict: {predict[0]} \n Conf: {predict[-1]:.2f}",fontsize=10*(num_imgs//10))

    plt.tight_layout()
    # plt.show()
    plt.savefig('./prediction_display.jpg')
    print("Kết quả cắt ảnh đã được lưu tại: './prediction_display.jpg' ")
