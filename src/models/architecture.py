# architecture.py

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import tensorflow


def construct_model_architecture():
    model = Sequential([
        # Normalise inputs so pixels are [0,1]
        tensorflow.keras.layers.Rescaling(1./255, input_shape=(224, 224, 3)),

        # Data Augmentation
        tensorflow.keras.layers.RandomFlip("horizontal_and_vertical"),
        tensorflow.keras.layers.RandomRotation((-0.1,0.1)), # % of 2*PI radians rotation
        tensorflow.keras.layers.RandomZoom(0.1),
        tensorflow.keras.layers.RandomTranslation(height_factor=(-0.1,0.1), width_factor=(-0.1,0.1)),
        
        # CNN Layers
        Conv2D(30, (3, 3), activation='relu'), 
        MaxPooling2D(pool_size=(2, 2)),
        
        Conv2D(60, (3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        
        Conv2D(120, (3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        
        Conv2D(240, (3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        
        Conv2D(480, (3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        
        Conv2D(960, (3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        
        Flatten(),
        Dense(240, activation='relu'),  
        Dropout(0.1),
        Dense(3, activation='softmax')
    ])

    # Default learning rate = 0.001
    # categorical_crossentropy used in multi-classification problems
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    return model