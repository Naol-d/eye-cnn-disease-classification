# data_augmenter.py

import os
import random
import tensorflow
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
from collections import Counter

SEED = 45513
random.seed(SEED)
tensorflow.random.set_seed(SEED) 


def get_datagen() -> ImageDataGenerator:
    return ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.15,
        height_shift_range=0.15,
        brightness_range=[0.9, 1.1],
        zoom_range=0.15,
        horizontal_flip=True, 
        fill_mode='nearest'
    )


# def setup_augmentation_dirs(base_path, class_names):
#     """
#     Creates the base directory and subdirectories for augmentation output.
#     """
#     os.makedirs(base_path, exist_ok=True)
#     # random.shuffle(class_names)
#     for cls in class_names:
#         os.makedirs(os.path.join(base_path, cls), exist_ok=True)

## == Old Code that was causing data leakage == ##
    
# def augment_and_save(path, augmented_path, class_name, target_count):
#     """
#     Augments images for a given class up to the target_count.
#     """
#     input_dir = os.path.join(path, class_name)
#     output_dir = os.path.join(augmented_path, class_name)
#     datagen = get_datagen() 
#     datagen.seed = SEED  
    
#     images_count = os.listdir(input_dir) 
#     num_existing = len(images_count) 
#     num_to_augment = target_count - num_existing 
#     if num_to_augment <= 0: 
#         print(f"Class '{class_name}' already has {num_existing} images, no augmentation needed.") 
#         return

#     # Calculate minimum augmentations per image required to meet the threshold to balance the class
#     augmentations_per_image = -(-num_to_augment // len(images_count))  

    
#     i = 0 
#     for img_name in images_count:
#         img_path = os.path.join(input_dir, img_name) 
#         img = tensorflow.keras.utils.load_img(img_path)  
#         img_array = tensorflow.keras.utils.img_to_array(img)  
#         img_array = img_array.reshape((1,) + img_array.shape) 

        
#         for n in range(augmentations_per_image):
#             batch = next(datagen.flow(img_array, batch_size=1))  
#             save_path = os.path.join(output_dir, f"aug_{n}_{img_name}")  
#             tensorflow.keras.utils.save_img(save_path, batch[0])  
#             i += 1 
#             if i >= num_to_augment: 
#                 break 
#         if i >= num_to_augment: 
#             break 

#     print(f"Augmented {i} images for class '{class_name}'.")




def augment_training_data_to_target(X_train, y_train, target_count=None, seed=SEED):
    """
    Augment only the current fold's training data until each class reaches target_count.

    If target_count is None, each minority class is augmented up to the majority-class
    count in the current training fold.

    Do not pass validation or test data into this function.
    """
    print("Initating augmentation to increase minority sample size")
    rng = np.random.default_rng(seed)
    datagen = get_datagen()

    class_counts = Counter(y_train)
    print("Class counts before fold augmentation:", class_counts)

    if target_count is None:
        target_count = max(class_counts.values())

    X_augmented = []
    y_augmented = []

    for cls, current_count in class_counts.items():
        num_to_generate = target_count - current_count

        if num_to_generate <= 0:
            print(f"Class {cls}: already has {current_count}, no augmentation needed.")
            continue

        print(f"Class {cls}: generating {num_to_generate} augmented images.")

        cls_indices = np.where(y_train == cls)[0]

        for _ in range(num_to_generate):
            selected_idx = rng.choice(cls_indices)
            img = X_train[selected_idx]

            augmented_img = datagen.random_transform(
                img,
                seed=int(rng.integers(0, 1_000_000))
            )

            augmented_img = np.clip(augmented_img, 0, 255).astype(X_train.dtype)

            X_augmented.append(augmented_img)
            y_augmented.append(cls)

    if len(X_augmented) == 0:
        return X_train, y_train

    X_augmented = np.array(X_augmented, dtype=X_train.dtype)
    y_augmented = np.array(y_augmented, dtype=y_train.dtype)

    X_train_balanced = np.concatenate([X_train, X_augmented], axis=0)
    y_train_balanced = np.concatenate([y_train, y_augmented], axis=0)

    shuffle_idx = rng.permutation(len(y_train_balanced))

    X_train_balanced = X_train_balanced[shuffle_idx]
    y_train_balanced = y_train_balanced[shuffle_idx]

    print("Class counts after fold augmentation:", Counter(y_train_balanced))

    return X_train_balanced, y_train_balanced