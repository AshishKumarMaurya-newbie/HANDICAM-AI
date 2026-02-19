import cv2
import numpy as np
import os
import mediapipe as mp
from tensorflow.keras.models import load_model  # type: ignore
from typing import Any
import pyttsx3

# Explicit Imports
from mediapipe.python.solutions import holistic as mp_holistic
from mediapipe.python.solutions import drawing_utils as mp_drawing

# --- SETUP ---
actions = np.array(['Hello', 'Thanks', 'Bye']) # Ensure these match your training labels exactly!
model = load_model('action.h5')

# Voice
engine = pyttsx3.init()
voices = engine.getProperty('voices')
# Set to Female voice (usually index 1) or Male (index 0)
engine.setProperty('voice', voices[1].id)  # type: ignore 

# Speed up the speech slightly (default is 200)
engine.setProperty('rate', 150)

# Colors for the bars (R, G, B)
colors = [(245,117,16), (117,245,16), (16,117,245)]

def prob_viz(res, actions, input_frame, colors, sentence):
    output_frame = input_frame.copy()
    
    # 1. Draw the Probability Bars (Uncommented just in case you want them back later)
    # for num, prob in enumerate(res):
    #     cv2.rectangle(output_frame, (0,60+num*40), (int(prob*100), 90+num*40), colors[num], -1)
    #     cv2.putText(output_frame, actions[num], (0, 85+num*40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2, cv2.LINE_AA)
        
    # 2. Draw the Sci-Fi UI (MOVED OUTSIDE THE LOOP)
    overlay = output_frame.copy()
    cv2.rectangle(overlay, (0,0), (640, 40), (245, 117, 16), -1) 
    alpha = 0.4  # Transparency Factor
    output_frame = cv2.addWeighted(overlay, alpha, output_frame, 1 - alpha, 0)

    # 3. Add a border to the text
    cv2.putText(output_frame, ' '.join(sentence), (3,30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 4, cv2.LINE_AA) # Black Outline
    cv2.putText(output_frame, ' '.join(sentence), (3,30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA) # White Text
        
    return output_frame

def extract_keypoints(results):
    if results.pose_landmarks:
        pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten()
    else:
        pose = np.zeros(33*4)
    if results.face_landmarks:
        face = np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]).flatten()
    else:
        face = np.zeros(468*3)
    if results.left_hand_landmarks:
        lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten()
    else:
        lh = np.zeros(21*3)
    if results.right_hand_landmarks:
        rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten()
    else:
        rh = np.zeros(21*3)
    return np.concatenate([pose, face, lh, rh])

# --- MAIN LOOP ---
sequence = []
sentence = []
predictions = []
threshold = 0.45  # Balanced threshold

cap = cv2.VideoCapture(0)

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        # Process
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results: Any = holistic.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        # Draw Landmarks
        if results.right_hand_landmarks:
            mp_drawing.draw_landmarks(image, results.right_hand_landmarks, list(mp_holistic.HAND_CONNECTIONS))
        if results.left_hand_landmarks:
            mp_drawing.draw_landmarks(image, results.left_hand_landmarks, list(mp_holistic.HAND_CONNECTIONS))
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(image, results.pose_landmarks, list(mp_holistic.POSE_CONNECTIONS))
        
        # Prediction
        keypoints = extract_keypoints(results)
        sequence.append(keypoints)
        sequence = sequence[-30:] # Last 30 frames
        
        if len(sequence) == 30:
            res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
            
            # --- VISUALIZATION LOGIC ---
            image = prob_viz(res, actions, image, colors, sentence)
            
            predictions.append(np.argmax(res))
            
            # Keep last 10 predictions for consistency check
            recent_preds = predictions[-10:] if len(predictions) >= 10 else predictions
            current_pred = np.argmax(res)
            
            # Flexible voting: require enough samples with majority agreement
            if len(recent_preds) >= 5:  # Need at least 5 predictions
                agreement = sum(1 for p in recent_preds if p == current_pred)
                threshold_count = max(3, len(recent_preds) // 2)  # Need majority
                if agreement >= threshold_count:
                    if res[current_pred] > threshold: 
                        if len(sentence) > 0: 
                            if actions[current_pred] != sentence[-1]:
                                sentence.append(actions[current_pred])
                                engine.say(actions[current_pred])
                                engine.runAndWait()
                        else:
                            sentence.append(actions[current_pred])
                            engine.say(actions[current_pred])
                            engine.runAndWait()

            if len(sentence) > 5: 
                sentence = sentence[-5:]

        cv2.imshow('Sign Language Translator', image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()