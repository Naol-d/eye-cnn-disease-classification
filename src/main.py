# main.py

import os
from collections import Counter

# modules
from data import load_images
from models import run_cross_validation, construct_model_architecture, evaluate_ensemble_from_weights

from config import (
    DATASET_PATH,
    AUGMENTED_PATH,
    CHECKPOINT_DIR,
    AVERAGED_MODELS_DIR,
    CLASS_NAMES,
    NORMAL_CLASS,
    CATARACT_CLASS,
    GLAUCOMA_CLASS,
    TARGET_COUNT,
    TEST_SIZE,
    RANDOM_STATE,
    N_SPLITS,
    MODEL_NUMBER,
)

def main():
    print("########################")
    print("Loading the data...")
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(AVERAGED_MODELS_DIR, exist_ok=True)    


    # dataset_path = '/scratch_tmp/grp/msc_appbio/AI/Assessment/eye-images'
    # augmented_path = '/scratch_tmp/users/k24103029/augmented_cell_images'

    Normal = os.path.join(DATASET_PATH, '1_normal')
    Cataract = os.path.join(DATASET_PATH, '2_cataract')
    Glaucoma = os.path.join(DATASET_PATH, '2_glaucoma')

    print("Number of Normal Eyes", len(os.listdir(Normal))) # Output: 300
    print("Number of Cataract Eyes", len(os.listdir(Cataract))) # Output : 100
    print("Number of Glaucoma Eyes", len(os.listdir(Glaucoma))) # Output: 101

    classes = CLASS_NAMES

    
    ## == Creates data leakage if I don't split the datasets first so ignore this code commented out below ==##
    
    # setup_augmentation_dirs(AUGMENTED_PATH, classes)
    # augment_and_save(DATASET_PATH, AUGMENTED_PATH, CATARACT_CLASS, target_count=TARGET_COUNT)
    # augment_and_save(DATASET_PATH, AUGMENTED_PATH, GLAUCOMA_CLASS, target_count=TARGET_COUNT)

    Aug_Normal = os.path.join(AUGMENTED_PATH, NORMAL_CLASS)
    Aug_Cataract = os.path.join(AUGMENTED_PATH, CATARACT_CLASS)
    Aug_Glaucoma = os.path.join(AUGMENTED_PATH, GLAUCOMA_CLASS)

    original_dirs = [Normal, Cataract, Glaucoma]
    augmented_dirs = [Aug_Normal, Aug_Cataract, Aug_Glaucoma]

    images, labels = load_images(original_dirs, augmented_dirs=None)

    print("Loaded images:", images.shape)
    print("Loaded labels:", labels.shape)
    print("Class distribution:", Counter(labels))

    ## ============= Training ============== #
    # ========== Reserve a final test set for the final model (20% of initial data) for the final generalised average model created
    # X_train_val -> 80% of data, images used for training/validation
    # X_test -> 20% of data, images for testing

    # y_train_val -> labels corresponding for images used in training/validation
    # y_test -> labels corresponding to images for testing.

    print("########################")
    print("Model Training has begun...")
    
    from sklearn.model_selection import train_test_split
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        images, labels, test_size=TEST_SIZE, stratify=labels, random_state=RANDOM_STATE)

    # checkpoint_dir = "/scratch_tmp/users/k24103029/final_ai_model/temp_models"
    # averaged_models= "/scratch_tmp/users/k24103029/final_ai_model/averaged_models"

    cv_results = run_cross_validation(
        X_train_val=X_train_val,
        y_train_val=y_train_val,
        labels=labels,
        checkpoint_dir=CHECKPOINT_DIR,
        averaged_models=AVERAGED_MODELS_DIR,
        n_splits=N_SPLITS,
    )

    model = construct_model_architecture()

    ensemble_results = evaluate_ensemble_from_weights(
        X_test=X_test,
        y_test=y_test,
        model_number=MODEL_NUMBER,
        model=model,
        averaged_models=AVERAGED_MODELS_DIR,
    )

    print("\nPipeline completed.")
    print("Final ensemble macro AUC:", ensemble_results["ensemble_macro_auc"])


if __name__ == "__main__":
    main()


