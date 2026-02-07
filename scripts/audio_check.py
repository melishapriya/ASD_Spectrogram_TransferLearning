import os
import librosa

base_path = "Autism Image and Audio Dataset/Main/Audio"

classes = {
    "AUTISM": 1,
    "NORMAL": 0
}

total_files = 0

for label_name, label in classes.items():
    folder_path = os.path.join(base_path, label_name)
    files = os.listdir(folder_path)
    
    print(f"\nClass: {label_name}")
    print("Number of files:", len(files))
    
    # Try loading just ONE file to test
    sample_file = files[0]
    sample_path = os.path.join(folder_path, sample_file)
    
    y, sr = librosa.load(sample_path, sr=16000)
    print(" Sample rate:", sr)
    print(" Audio length:", len(y))
    
    total_files += len(files)

print("\nTotal audio files:", total_files)
