import os
import sys
import cv2
import numpy as np
import joblib
from tensorflow.keras.models import model_from_json

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.features.lbp_extractor import extract_lbp_from_array

def load_models():
    """Load trained models"""
    with open('models/model.json', 'r') as f:
        cnn_model = model_from_json(f.read())
    cnn_model.load_weights('models/model_weights.h5')
    svm_model = joblib.load('models/svm_model.pkl')
    feature_extractor = joblib.load('models/feature_extractor.pkl')
    return cnn_model, svm_model, feature_extractor

def predict_image(image_path, cnn_model, svm_model, feature_extractor):
    """Predict single image"""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot load: {image_path}")
    
    # Extract LBP
    lbp_features = extract_lbp_from_array(img)
    
    # Process for CNN
    img_resized = cv2.resize(img, (128, 128))
    img_normalized = img_resized / 255.0
    img_normalized = np.expand_dims(img_normalized, axis=0)
    
    # Extract CNN features
    cnn_features = feature_extractor.predict(img_normalized)
    cnn_features = cnn_features.reshape(1, -1)
    
    # Combine features
    lbp_features = lbp_features.reshape(1, -1)
    hybrid = np.concatenate([cnn_features, lbp_features], axis=1)
    
    # Predict
    prediction = svm_model.predict(hybrid)[0]
    proba = svm_model.predict_proba(hybrid)[0]
    
    result = "FAKE" if prediction == 0 else "REAL"
    confidence = proba[0] if prediction == 0 else proba[1]
    
    return result, confidence

def main():
    print("Loading models...")
    cnn_model, svm_model, feature_extractor = load_models()
    print("Models ready!\n")
    
    if len(sys.argv) > 2 and sys.argv[1] == '--image':
        image_path = sys.argv[2]
        if not os.path.exists(image_path):
            print(f"Error: {image_path} not found")
            return
        
        result, confidence = predict_image(image_path, cnn_model, svm_model, feature_extractor)
        print(f"\n🔍 Result: {result}")
        print(f"📊 Confidence: {confidence * 100:.2f}%")
    
    else:
        test_dir = 'tests/test_images'
        if os.path.exists(test_dir):
            print("Testing all images:\n" + "-" * 40)
            for img_file in os.listdir(test_dir):
                if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(test_dir, img_file)
                    result, confidence = predict_image(img_path, cnn_model, svm_model, feature_extractor)
                    print(f"{img_file:20} → {result:6} ({confidence*100:.1f}%)")
            print("-" * 40)
        else:
            print("Usage: python src/predict.py --image <path>")

if __name__ == "__main__":
    main()