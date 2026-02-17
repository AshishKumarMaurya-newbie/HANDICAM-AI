import cv2
import mediapipe as mp
from typing import Any

# 1. Explicit Imports to fix the "solutions" error
from mediapipe.python.solutions import holistic as mp_holistic
from mediapipe.python.solutions import drawing_utils as mp_drawing

# 2. Connect to Webcam
cap = cv2.VideoCapture(0)

# 3. Start the MediaPipe Model
with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # 4. Process image
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False 
        
        results: Any = holistic.process(image)
        
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        # 5. Draw Landmarks
        # We wrap the connections in list() to silence the Pylance errors
        
        # Draw Face
        if results.face_landmarks:
            mp_drawing.draw_landmarks(
                image, 
                results.face_landmarks, 
                list(mp_holistic.FACEMESH_TESSELATION), # <--- Fixed with list()
                mp_drawing.DrawingSpec(color=(80,110,10), thickness=1, circle_radius=1),
                mp_drawing.DrawingSpec(color=(80,256,121), thickness=1, circle_radius=1)
            )
        
        # Draw Right Hand
        if results.right_hand_landmarks:
            mp_drawing.draw_landmarks(
                image, 
                results.right_hand_landmarks, 
                list(mp_holistic.HAND_CONNECTIONS) # <--- Fixed with list()
            )

        # Draw Left Hand
        if results.left_hand_landmarks:
            mp_drawing.draw_landmarks(
                image, 
                results.left_hand_landmarks, 
                list(mp_holistic.HAND_CONNECTIONS) # <--- Fixed with list()
            )
            
        # Draw Pose
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                image, 
                results.pose_landmarks, 
                list(mp_holistic.POSE_CONNECTIONS) # <--- Fixed with list()
            )

        cv2.imshow('Sign Language Feed', image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()