import requests
import numpy as np

# 1. Create fake test data (30 frames of 1662 zeros)
# In reality, this would be the live data from MediaPipe
test_sequence = np.zeros((30, 1662)).tolist()

# 2. Package it into the JSON format our API expects
payload = {
    "sequence": test_sequence
}

# 3. Fire the POST request to your local server
print("Sending request to API...")
response = requests.post("http://127.0.0.1:8000/predict", json=payload)

# 4. Print the result
if response.status_code == 200:
    print("SUCCESS! The server responded with:")
    print(response.json())
else:
    print(f"FAILED! Status Code: {response.status_code}")
    print(response.text)