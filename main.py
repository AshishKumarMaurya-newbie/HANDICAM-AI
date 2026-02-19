from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
from keras.models import load_model  # type: ignore
import uvicorn

# --- 1. SERVER SETUP & MODEL LOADING ---
# We load the model HERE, outside the endpoint. 
# A classic junior mistake is loading the model inside the predict function, 
# which crashes the server because it reloads the 50MB brain on every single click.
print("Booting up inference engine. Loading action.h5...")
model = load_model('action.h5')
actions = np.array(['Hello', 'Thanks', 'Bye'])

app = FastAPI(
    title="Sign Language ML API",
    description="LSTM Neural Network for Real-Time Gesture Recognition",
    version="1.0.0"
)
print("Engine Online. Ready for requests.")

# --- 2. DATA VALIDATION (PYDANTIC) ---
# This strictly defines what the API accepts. 
# If a client sends garbage data, FastAPI automatically blocks it.
class KeypointRequest(BaseModel):
    # Expecting a 2D list: 30 frames x 1662 coordinates
    sequence: list[list[float]]

# --- 3. THE ENDPOINT ---
@app.post("/predict")
async def predict_sign(payload: KeypointRequest):
    try:
        # Convert incoming JSON list to NumPy array
        seq_array = np.array(payload.sequence)
        
        # Validation: Ensure the math shape is exactly what the LSTM expects
        if seq_array.shape != (30, 1662):
            raise HTTPException(
                status_code=400, 
                detail=f"Invalid data shape. Expected (30, 1662), but got {seq_array.shape}"
            )

        # Run inference: expand_dims adds the "batch" dimension -> (1, 30, 1662)
        res = model.predict(np.expand_dims(seq_array, axis=0), verbose=0)[0]
        
        # Extract the highest probability
        best_match_index = np.argmax(res)
        confidence = float(res[best_match_index])
        predicted_action = actions[best_match_index]

        # Return the clean JSON response
        return {
            "prediction": predicted_action,
            "confidence": round(confidence, 4)
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference Error: {str(e)}")

# --- 4. SERVER EXECUTION ---
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)