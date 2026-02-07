import os
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt

audio_base = "data/Main/Audio"
spec_base = "data/spectrogram"

classes = ["AUTISM", "NORMAL"]

for cls in classes:
    audio_folder = os.path.join(audio_base, cls)
    spec_folder = os.path.join(spec_base, cls)

    os.makedirs(spec_folder, exist_ok=True)

    files = os.listdir(audio_folder)

    for file in files:
        path = os.path.join(audio_folder, file)

        y, sr = librosa.load(path, sr=16000)

        # Spectrogram
        S = librosa.feature.melspectrogram(y=y, sr=sr)
        S_db = librosa.power_to_db(S, ref=np.max)

        plt.figure(figsize=(3,3))
        librosa.display.specshow(S_db, sr=sr, cmap='magma')
        plt.axis('off')

        save_path = os.path.join(spec_folder, file.replace(".wav", ".png"))
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
        plt.close()

print("Spectrogram generation completed!")
