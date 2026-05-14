DATASET_PATH = "/workspace/data/raw_data/eye-images"
AUGMENTED_PATH = "/workspace/data/augmented_cell_images"

CHECKPOINT_DIR = "/workspace/model_storage/temp_models"
AVERAGED_MODELS_DIR = "/workspace/model_storage/averaged_models"

CLASS_NAMES = ["1_normal", "2_cataract", "2_glaucoma"]
NORMAL_CLASS = "1_normal"
CATARACT_CLASS = "2_cataract"
GLAUCOMA_CLASS = "2_glaucoma"
TARGET_COUNT = 300
MODEL_NUMBER = 5

TEST_SIZE = 0.2
RANDOM_STATE = 45124
N_SPLITS = 5