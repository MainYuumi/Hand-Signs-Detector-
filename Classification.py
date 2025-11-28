import cv2
import numpy as np
import math
import tensorflow as tf
from cvzone.HandTrackingModule import HandDetector


class FixedClassifier:
    def __init__(self, model_path, labels_path):
        self.model_path = model_path
        self.labels_path = labels_path

        # Read labels
        with open(labels_path, 'r') as f:
            self.labels = [line.strip() for line in f.readlines()]

        # Load the model with fixes for compatibility
        self.model = self._load_model_fixed()

    def _load_model_fixed(self):
        """Load model with compatibility fixes"""
        try:
            # Method 1: Try loading with custom objects
            custom_objects = {'DepthwiseConv2D': tf.keras.layers.DepthwiseConv2D}
            model = tf.keras.models.load_model(
                self.model_path,
                compile=False,
                custom_objects=custom_objects
            )
            print("✓ Model loaded successfully with custom objects!")
            return model
        except Exception as e:
            print(f"Method 1 failed: {e}")

        try:
            # Method 2: Try loading with safe_mode=False
            model = tf.keras.models.load_model(
                self.model_path,
                compile=False,
                safe_mode=False
            )
            print("✓ Model loaded successfully with safe_mode=False!")
            return model
        except Exception as e:
            print(f"Method 2 failed: {e}")

        try:
            # Method 3: Skip incompatible layers
            model = tf.keras.models.load_model(
                self.model_path,
                compile=False,
                skip_validation=True
            )
            print("✓ Model loaded with skip_validation!")
            return model
        except Exception as e:
            print(f"Method 3 failed: {e}")
            print("❌ Could not load the model. Using manual classification.")
            return None

    def getPrediction(self, img):
        """Get prediction from the actual trained model"""
        if self.model is not None:
            return self._model_prediction(img)
        else:
            return self._manual_fallback(img)

    def _model_prediction(self, img):
        """Use the actual trained model for prediction"""
        try:
            # Preprocess image exactly like during training
            img_processed = cv2.resize(img, (224, 224))  # Standard size for most models
            img_processed = img_processed.astype('float32') / 255.0  # Normalize
            img_processed = np.expand_dims(img_processed, axis=0)  # Add batch dimension

            # Get prediction from actual model
            predictions = self.model.predict(img_processed, verbose=0)
            index = np.argmax(predictions[0])
            confidence = predictions[0][index]

            return predictions[0], index, confidence

        except Exception as e:
            print(f"Model prediction error: {e}")
            return self._manual_fallback(img)

    def _manual_fallback(self, img):
        """Fallback if model fails"""
        h, w = img.shape[:2]
        if h == 0 or w == 0:
            return np.zeros(len(self.labels)), 0, 0.0

        aspect_ratio = h / w

        # Better fallback logic
        if aspect_ratio > 1.6:
            index = 0  # A - tall
        elif aspect_ratio > 1.1:
            index = 1  # B - medium
        else:
            index = 2  # C - wide

        prediction = np.zeros(len(self.labels))
        prediction[index] = 0.7  # Medium confidence for fallback
        return prediction, index, 0.7


# Initialize camera and detector
cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands=1)

print("Loading classifier...")
classifier = FixedClassifier("Model/keras_model.h5", "Model/labels.txt")

offset = 20
imgSize = 300

print("Hand Sign Classification Started!")
print("Show A, B, or C hand signs to your webcam")
print("Press 'q' to quit")

while True:
    success, img = cap.read()
    if not success:
        continue

    imgOutput = img.copy()
    hands, img = detector.findHands(img)

    predicted_letter = "No Hand"
    confidence = 0.0

    if hands:
        hand = hands[0]
        x, y, w, h = hand['bbox']

        imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255

        # Ensure crop coordinates are within image bounds
        x1 = max(0, x - offset)
        y1 = max(0, y - offset)
        x2 = min(img.shape[1], x + w + offset)
        y2 = min(img.shape[0], y + h + offset)

        imgCrop = img[y1:y2, x1:x2]

        if imgCrop.size > 0:
            aspectRatio = h / w

            # Process hand image
            if aspectRatio > 1:
                k = imgSize / h
                wCal = math.ceil(k * w)
                imgResize = cv2.resize(imgCrop, (wCal, imgSize))
                wGap = math.ceil((imgSize - wCal) / 2)
                imgWhite[:, wGap:wCal + wGap] = imgResize
            else:
                k = imgSize / w
                hCal = math.ceil(k * h)
                imgResize = cv2.resize(imgCrop, (imgSize, hCal))
                hGap = math.ceil((imgSize - hCal) / 2)
                imgWhite[hGap:hCal + hGap, :] = imgResize

            # GET PREDICTION FROM ACTUAL MODEL
            prediction, index, confidence = classifier.getPrediction(imgWhite)
            predicted_letter = classifier.labels[index]

            # Show processed images
            cv2.imshow("ImageCrop", imgCrop)
            cv2.imshow("ImageWhite", imgWhite)

    # DISPLAY PREDICTION ON SCREEN
    cv2.putText(imgOutput, f"Prediction: {predicted_letter}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(imgOutput, f"Confidence: {confidence:.2f}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # Show model status
    status = "Using Trained Model" if classifier.model is not None else "Using Fallback"
    cv2.putText(imgOutput, f"Status: {status}", (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    if hands and predicted_letter != "No Hand":
        # Draw bounding box
        cv2.rectangle(imgOutput, (x1, y1), (x2, y2), (0, 255, 0), 3)

        # Draw label with background for better visibility
        text_size = cv2.getTextSize(predicted_letter, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 3)[0]
        cv2.rectangle(imgOutput, (x, y - text_size[1] - 10),
                      (x + text_size[0] + 10, y), (0, 255, 0), -1)
        cv2.putText(imgOutput, predicted_letter, (x + 5, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)

    cv2.imshow("Hand Sign Classification", imgOutput)

    # Print to console for debugging
    if predicted_letter != "No Hand":
        print(f"Predicted: {predicted_letter} (Confidence: {confidence:.2f})")

    key = cv2.waitKey(1)
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Classification stopped.")