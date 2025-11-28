import cv2
import numpy as np
import math
import time
import os
from cvzone.HandTrackingModule import HandDetector

# Initialize camera and detector
cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands=1)  # Changed to 1 hand for consistent data
offset = 20
imgSize = 300
folder = "data/C"  # Fixed typo: 'foler' to 'folder'
counter = 0

# Create folder if it doesn't exist
if not os.path.exists(folder):
    os.makedirs(folder)

print("Data Collection Started!")
print("Press 's' to save image")
print("Press 'q' to quit")

while True:
    success, img = cap.read()
    if not success:
        continue

    hands, img = detector.findHands(img)  # Use the processed image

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

        # Only process if we have a valid crop
        if imgCrop.size > 0:
            aspectRatio = h / w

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

            # Display the processed images
            cv2.imshow("ImageCrop", imgCrop)
            cv2.imshow("ImageWhite", imgWhite)

            # Display bounding box and info on main image
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 4)
            cv2.putText(img, f"Images Saved: {counter}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)

    # Display main image
    cv2.imshow("Image", img)

    key = cv2.waitKey(1)
    if key == ord('s') and hands:  # Only save if hand is detected
        counter += 1
        timestamp = int(time.time() * 1000)  # More unique timestamp
        cv2.imwrite(f'{folder}/Image_{timestamp}.jpg', imgWhite)
        print(f"Image saved: {counter}")

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"Data collection completed! Total images: {counter}")