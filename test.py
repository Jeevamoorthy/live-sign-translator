# test_model.py (Version 2 - with Hand Detection)

import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import mediapipe as mp # Import MediaPipe

# ============ CONFIG ============
MODEL_PATH = r"C:\Users\jeeva\live_sign_translator\models\letter_classifier_26classnew.pth"
NUM_CLASSES = 26
CLASS_NAMES = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 
               'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']
# ================================

# --- 1. Load Your Classifier Model ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Using device: {device}")

model = models.mobilenet_v2()
model.classifier[1] = nn.Linear(model.last_channel, NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()
print("✅ Sign Classifier loaded successfully!")

# --- 2. Initialize MediaPipe Hand Detector ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils
print("✅ Hand Detector loaded successfully!")

# --- 3. Define Image Transformations for Classifier ---
transform = transforms.Compose([
    # This transform is now applied to the CROPPED hand image
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# --- 4. Initialize Webcam ---
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("\n🔥 Starting live test with hand detection. Press 'q' to quit.")

# --- 5. Main Loop ---
while True:
    ret, frame = cap.read()
    if not ret: break
    frame = cv2.flip(frame, 1)
    
    # Convert the BGR image to RGB for MediaPipe
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)
    
    display_text = "---"

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # --- Draw landmarks for visualization ---
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # --- Extract Bounding Box ---
            h, w, _ = frame.shape
            x_coords = [landmark.x for landmark in hand_landmarks.landmark]
            y_coords = [landmark.y for landmark in hand_landmarks.landmark]
            
            x1, x2 = int(min(x_coords) * w), int(max(x_coords) * w)
            y1, y2 = int(min(y_coords) * h), int(max(y_coords) * h)
            
            # Add some padding to the bounding box
            padding = 30
            x1 = max(0, x1 - padding)
            y1 = max(0, y1 - padding)
            x2 = min(w, x2 + padding)
            y2 = min(h, y2 + padding)
            
            # --- Crop the Hand and Classify ---
            cropped_hand = frame[y1:y2, x1:x2]
            
            if cropped_hand.size > 0:
                image_pil = Image.fromarray(cv2.cvtColor(cropped_hand, cv2.COLOR_BGR2RGB))
                image_tensor = transform(image_pil).unsqueeze(0).to(device)

                with torch.no_grad():
                    output = model(image_tensor)
                    probabilities = torch.nn.functional.softmax(output[0], dim=0)
                    confidence, predicted_idx = torch.max(probabilities, 0)
                
                predicted_class = CLASS_NAMES[predicted_idx.item()]
                confidence_score = confidence.item() * 100
                display_text = f"{predicted_class} ({confidence_score:.1f}%)"

                # Draw the bounding box and text
                text_color = (0, 255, 0) if confidence_score > 75 else (0, 255, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), text_color, 2)
                cv2.putText(frame, display_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                            1, text_color, 2, cv2.LINE_AA)
            break # Process only one hand

    cv2.imshow('Live Model Test - Two-Stage Pipeline', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'): break

# --- 6. Cleanup ---
print("👋 Exiting.")
cap.release()
hands.close()
cv2.destroyAllWindows()