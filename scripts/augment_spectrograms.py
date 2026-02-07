import os
import cv2
import numpy as np

input_base = "data/spectrogram"
output_base = "data/augmented"

classes = ["AUTISM", "NORMAL"]

def augment(img):
    aug_list = []

    # flip
    aug_list.append(cv2.flip(img, 1))

    # brightness
    aug_list.append(cv2.convertScaleAbs(img, alpha=1.2, beta=30))
    aug_list.append(cv2.convertScaleAbs(img, alpha=0.8, beta=-30))

    # blur
    aug_list.append(cv2.GaussianBlur(img, (5,5), 0))

    # noise
    noise = np.random.randint(0, 20, img.shape, dtype='uint8')
    aug_list.append(cv2.add(img, noise))

    return aug_list

for cls in classes:
    in_folder = os.path.join(input_base, cls)
    out_folder = os.path.join(output_base, cls)

    os.makedirs(out_folder, exist_ok=True)

    files = os.listdir(in_folder)

    for file in files:
        path = os.path.join(in_folder, file)
        img = cv2.imread(path)

        base_name = file.split(".")[0]

        # save original
        cv2.imwrite(os.path.join(out_folder, f"{base_name}_orig.png"), img)

        augs = augment(img)

        for i, aug in enumerate(augs):
            cv2.imwrite(os.path.join(out_folder, f"{base_name}_aug{i}.png"), aug)

print("Augmentation completed!")
