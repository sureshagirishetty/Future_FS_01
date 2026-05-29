import os
import numpy as np
import cv2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import joblib
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.features.lbp_extractor import extract_lbp_from_array

IMG_HEIGHT = 128
IMG_WIDTH = 128
BATCH_SIZE = 32
EPOCHS = 25

def load_data(data_dir):
    """Load images and extract features"""
    images = []
    labels = []
    lbp_features = []
    classes = ['Fake', 'Real']
    
    for label_idx, class_name in enumerate(classes):
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.exists(class_dir):
            print(f"Warning: {class_dir} not found")
            continue
            
        for img_file in os.listdir(class_dir):
            if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(class_dir, img_file)
                img = cv2.imread(img_path)
                if img is None:
                    continue
                    
                img = cv2.resize(img, (IMG_HEIGHT, IMG_WIDTH))
                images.append(img)
                labels.append(label_idx)
                lbp_hist = extract_lbp_from_array(img)
                lbp_features.append(lbp_hist)
    
    return np.array(images), np.array(labels), np.array(lbp_features)

def create_cnn_model():
    """Create CNN model"""
    model = Sequential([
        Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
        Conv2D(32, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    return model

def train():
    print("=" * 50)
    print("FAKE IMAGE DETECTION - TRAINING")
    print("=" * 50)
    
    # Load data
    print("\n[1/4] Loading training data...")
    X_train, y_train, lbp_train = load_data('data/train')
    print(f"Training samples: {len(X_train)}")
    
    print("\n[2/4] Loading validation data...")
    X_val, y_val, lbp_val = load_data('data/validation')
    print(f"Validation samples: {len(X_val)}")
    
    # Normalize
    X_train = X_train / 255.0
    X_val = X_val / 255.0
    
    # Train CNN
    print("\n[3/4] Training CNN...")
    cnn_model = create_cnn_model()
    cnn_model.summary()
    
    checkpoint = ModelCheckpoint('models/best_cnn.h5', save_best_only=True, monitor='val_accuracy')
    early_stop = EarlyStopping(monitor='val_loss', patience=5)
    
    cnn_model.fit(X_train, y_train,
                  validation_data=(X_val, y_val),
                  epochs=EPOCHS,
                  batch_size=BATCH_SIZE,
                  callbacks=[checkpoint, early_stop],
                  verbose=1)
    
    # Extract features
    print("\n[4/4] Creating hybrid features...")
    feature_extractor = Sequential(cnn_model.layers[:-1])
    train_cnn_feat = feature_extractor.predict(X_train)
    val_cnn_feat = feature_extractor.predict(X_val)
    
    train_hybrid = np.concatenate([train_cnn_feat, lbp_train], axis=1)
    val_hybrid = np.concatenate([val_cnn_feat, lbp_val], axis=1)
    
    # Train SVM
    print("\n[5/4] Training SVM...")
    svm = SVC(kernel='rbf', probability=True, random_state=42)
    svm.fit(train_hybrid, y_train)
    
    # Evaluate
    y_pred = svm.predict(val_hybrid)
    accuracy = accuracy_score(y_val, y_pred)
    print(f"\n✅ Validation Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_val, y_pred, target_names=['Fake', 'Real']))
    
    # Save models
    print("\n💾 Saving models...")
    with open('models/model.json', 'w') as f:
        f.write(cnn_model.to_json())
    cnn_model.save_weights('models/model_weights.h5')
    joblib.dump(svm, 'models/svm_model.pkl')
    joblib.dump(feature_extractor, 'models/feature_extractor.pkl')
    
    print("✅ Training complete!")

if __name__ == "__main__":
    train()