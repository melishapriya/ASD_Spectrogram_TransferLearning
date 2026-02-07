import os
import librosa
import numpy as np
import pickle

base_path = "Autism Image and Audio Dataset/Main/Audio"

classes = {
    "AUTISM": 1,
    "NORMAL": 0
}

X = []  # features
y = []  # labels

for class_name, label in classes.items():
    folder = os.path.join(base_path, class_name)
    files = os.listdir(folder)

    for file in files:
        file_path = os.path.join(folder, file)

        # Load audio
        audio, sr = librosa.load(file_path, sr=16000)

        # Extract MFCC
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)

        # Take mean (fixed size feature)
        mfcc_mean = np.mean(mfcc.T, axis=0)

        X.append(mfcc_mean)
        y.append(label)

print("MFCC extraction completed")
print("Total samples:", len(X))

# Save features
with open("mfcc_features.pkl", "wb") as f:
    pickle.dump((X, y), f)

print("Features saved as mfcc_features.pkl")
