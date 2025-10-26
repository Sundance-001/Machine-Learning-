# predict_digit.py
from joblib import load
from image_processor import preprocess_digit_image

# Load the pre-trained model and scaler
knn = load("knn_model.joblib")
scaler = load("scaler.joblib")

# Path to your custom image (from phone)
img_path = r"C:\Users\gh\Desktop\ML demo\KNN Algorithm\handwritting classifier\images\digit_8.jpg"

# Preprocess your image using your function
digit_ready = preprocess_digit_image(img_path, scaler=scaler, show_steps=True)

# Predict
prediction = knn.predict(digit_ready)
print(f"Predicted Digit: {prediction[0]}")

