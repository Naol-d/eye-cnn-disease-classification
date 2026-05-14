# load_images.py

import os
import cv2  
import numpy as np

def load_images(original_dirs, augmented_dirs=None, n_images=900000):

    images = []
    labels = []

    # A helper function to process directories
    def process_directories(directories, start_label):
        nonlocal images, labels
        for label, sub_dir in enumerate(directories, start=start_label):
            num = 1
            for file_name in os.listdir(sub_dir):
                if num > n_images:
                    break
                img_path = os.path.join(sub_dir, file_name)
                img = cv2.imread(img_path)
                if img is not None:
                    img = cv2.resize(img, (224, 224))  # Resize to consistent shape
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert to RGB
                    images.append(img)
                    labels.append(label)  # Assign label based on directory index
                    num += 1

    # A function to load the original images from their corresponding directories
    process_directories(original_dirs, start_label=0)

    # A function to load the augmented images from their corresponding directories, if provided
    if augmented_dirs:
        process_directories(augmented_dirs, start_label=0)  # Setting start labels to 0 insures labels are consistent with the original image labels

    return np.array(images), np.array(labels)