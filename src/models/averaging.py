# averaging.py

import os
from tensorflow.keras.models import Sequential

import numpy as np
import copy


def aggregate_top_models(model, history, fold, checkpoint_dir, averaged_models, top_k=10, start_epoch=100):
    """
    Averages the top_k models based on validation loss starting from start_epoch.
    Saves the aggregated model weights to averaged_models.

    Returns:
        aggregation_model: Keras model with averaged weights
        mean_accuracy_top_epochs: mean val accuracy across top_k epochs
    """

    # ===== Identify top 10 epochs based on validation loss 
    val_loss = history.history['val_loss'][start_epoch:]
    top_epochs = sorted(range(start_epoch, len(history.history['val_loss'])), key=lambda i: val_loss[i - start_epoch])[:top_k]
    print(f"Top {top_k} epochs for Fold {fold + 1}: {top_epochs}")
    

    # ======== Calculate Accuracy from selected epoches
    # Calculate accuracy based on top epochs
    top_epoch_accuracies = [history.history['val_accuracy'][epoch] for epoch in top_epochs]
    mean_accuracy_top_epochs = np.mean(top_epoch_accuracies)

    val_accuracy = history.history['val_accuracy'][-1]

    # Ensures that model is duplicated from the original model to prevent overwriting
    aggregation_model = Sequential.from_config(model.get_config())

    # ===== Load and average weights from the top 10 epochs
    avg_weights = []
    for epoch in top_epochs:
        checkpoint_path = os.path.join(checkpoint_dir, f"fold{fold}_epoch{epoch + 1:03d}.weights.h5")
        aggregation_model.load_weights(checkpoint_path)
        weights = aggregation_model.get_weights()
        avg_weights.append(copy.deepcopy(weights))

    # Average weights layer-wise
    final_weights = []
    for layer_idx in range(len(avg_weights[0])):
        layer_weights = []
        for w in avg_weights:
            layer_weights.append(w[layer_idx])
    
        layer_weights_avg = np.mean(layer_weights, axis=0)
        final_weights.append(layer_weights_avg)

    
    aggregation_model.set_weights(final_weights)
    averaged_model_path = os.path.join(averaged_models, f"fold{fold}_averaged_model.weights.h5")
    aggregation_model.save_weights(averaged_model_path)
    print(f"Averaged model for Fold {fold + 1} saved at {averaged_model_path}")

    # Cleanup: delete intermediate checkpoints
    for epoch in range(1, len(history.history['val_loss']) + 1):
        checkpoint_path = os.path.join(checkpoint_dir, f"fold{fold}_epoch{epoch:03d}.weights.h5")
        if os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)

    return aggregation_model, mean_accuracy_top_epochs, val_accuracy