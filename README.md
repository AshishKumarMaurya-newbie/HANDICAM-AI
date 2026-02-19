# Real-Time Sign Language Interpreter (End-to-End ML Pipeline)

A real-time computer vision application that translates dynamic sign language gestures into spoken English. This project demonstrates a complete machine learning pipeline built entirely from scratch—from custom data collection to sequential neural network inference.

## 🧠 Custom Dataset Creation & Training
Rather than relying on pre-existing video datasets (which require heavy pixel-based processing), this model is trained on a custom, lightweight kinematic dataset engineered specifically for this project:
* **Data Collection Pipeline:** Developed a dedicated capture script using OpenCV and Google MediaPipe Holistic to extract exact 3D coordinates (1,662 keypoints per frame) from live actions.
* **Time-Series Formatting:** Transformed the spatial coordinate data into temporal sequences (`30 frames x 1662 coordinates`) and saved them as NumPy arrays.
* **Model Training:** Designed and trained a custom LSTM (Long Short-Term Memory) neural network from the ground up to read these sequential arrays and classify the temporal motion.

## ⚙️ Real-Time System Architecture
1. **Vision Layer (Live Extraction):** Captures webcam feeds at 30 FPS, utilizing MediaPipe to map the X, Y, and Z positions of the user's face, posture, and both hands in real-time.
2. **Inference Engine:** Feeds the live rolling arrays into the trained LSTM model (TensorFlow/Keras) for action classification.
3. **Stabilization & Output Gate:** Features a logic gate requiring a 10-frame agreement and >70% confidence threshold to prevent hallucinated outputs, ultimately triggering a pyttsx3 Text-to-Speech engine.

## 🛠️ Tech Stack
* **Language:** Python
* **Machine Learning:** TensorFlow, Keras, Scikit-Learn
* **Computer Vision:** OpenCV, MediaPipe
* **Data Processing:** NumPy

## 🚀 Quick Start
1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Run the inference engine: `python inference.py`

*(Note: The model is currently trained on a targeted dataset for 'Hello', 'Thanks', and 'Bye'. To scale the vocabulary, use the included `collect_data.py` and `train_model.py` scripts.)*