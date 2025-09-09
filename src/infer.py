# src/infer.py (Final Version with Two-Stage Pipeline)

import torch
import torch.nn as nn
from torchvision import models, transforms
import numpy as np
from PIL import Image
import cv2
from collections import deque
import mediapipe as mp # Import MediaPipe

# --- CONFIGURATION ---
# Make sure this points to your latest and best model
MODEL_PATH = r"C:\Users\jeeva\live_sign_translator\models\letter_classifier_26classnew.pth"
NUM_CLASSES = 26
CLASS_NAMES = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 
               'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']

class InferencePipeline:
    def __init__(self):
        # --- Device and State Setup ---
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.prediction_history = deque(maxlen=15)
        self.current_word = []
        self.last_added_letter = None
        
        # --- Load Classifier Model ---
        self.classifier_model = self._load_classifier_model()
        self.transform = self._get_transform()
        
        # --- Initialize MediaPipe Hand Detector ---
        self.mp_hands = mp.solutions.hands
        self.hands_detector = self.mp_hands.Hands(
            static_image_mode=False, 
            max_num_hands=1, 
            min_detection_confidence=0.5
        )

    def _load_classifier_model(self):
        """Loads your pre-trained sign language classifier."""
        model = models.mobilenet_v2()
        model.classifier[1] = nn.Linear(model.last_channel, NUM_CLASSES)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=self.device))
        model = model.to(self.device)
        model.eval()
        return model

    def _get_transform(self):
        """Returns image transformations for the classifier."""
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

    def process_frame(self, frame: np.ndarray):
        """
        Processes a single video frame using a two-stage pipeline:
        1. Detect the hand using MediaPipe.
        2. Classify the cropped hand image using your PyTorch model.
        """
        current_prediction = None
        
        # Convert the BGR image to RGB for MediaPipe
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False # Improve performance
        results = self.hands_detector.process(image_rgb)
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # --- Extract Bounding Box of the Hand ---
                h, w, _ = frame.shape
                x_coords = [landmark.x for landmark in hand_landmarks.landmark]
                y_coords = [landmark.y for landmark in hand_landmarks.landmark]
                
                x1, x2 = int(min(x_coords) * w), int(max(x_coords) * w)
                y1, y2 = int(min(y_coords) * h), int(max(y_coords) * h)
                
                padding = 30
                x1 = max(0, x1 - padding)
                y1 = max(0, y1 - padding)
                x2 = min(w, x2 + padding)
                y2 = min(h, y2 + padding)
                
                # --- Crop the Hand and Classify ---
                cropped_hand = frame[y1:y2, x1:x2]
                
                if cropped_hand.size > 0:
                    image_pil = Image.fromarray(cv2.cvtColor(cropped_hand, cv2.COLOR_BGR2RGB))
                    image_tensor = self.transform(image_pil).unsqueeze(0).to(self.device)

                    with torch.no_grad():
                        output = self.classifier_model(image_tensor)
                        probabilities = torch.nn.functional.softmax(output[0], dim=0)
                        confidence, predicted_idx = torch.max(probabilities, 0)
                    
                    # Use a reasonable confidence threshold now that we're looking at the hand
                    if confidence.item() > 0.80:
                        current_prediction = CLASS_NAMES[predicted_idx.item()]
                break # Only process one hand
        
        # --- Stabilization and Word Formation Logic (Unchanged) ---
        self.prediction_history.append(current_prediction)
        
        stable_letter = None
        if len(self.prediction_history) == self.prediction_history.maxlen and len(set(self.prediction_history)) == 1:
            stable_letter = self.prediction_history[0]

        if stable_letter is not None and stable_letter != self.last_added_letter:
            self.current_word.append(stable_letter)
            self.last_added_letter = stable_letter
        
        if stable_letter is None:
            self.last_added_letter = None

        return {
            "stable_letter": stable_letter if stable_letter else "---",
            "current_word": "".join(self.current_word)
        }

    def clear_word(self):
        """Clears the current word state."""
        self.current_word = []
        self.prediction_history.clear()
        self.last_added_letter = None