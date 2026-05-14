# model_training.py

# Local Module Import
from .architecture import construct_model_architecture
from .averaging import aggregate_top_models
from data import augment_training_data_to_target

# Libraries
import os
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import roc_curve, auc

from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping


import numpy as np
import matplotlib.pyplot as plt

from config import (RANDOM_STATE, TARGET_COUNT)


# ========= Arrays
# Arrays to store metrics across folds
# fold_accuracies = []
# fold_classification_reports = []
# fold_confusion_matrices = []

# agg_fold_accuracies = []
# agg_fold_classification_reports = [] # aggregated model classification reports
# agg_fold_confusion_matrices = [] # aggregated model confusion matrices

# fold_roc_aucs = []  # Macro-average AUC for each fold
# agg_fold_roc_aucs = []
# class_roc_aucs = {0: [], 1: [], 2: []}  # Per-class AUCs


class ConditionalCheckpoint(ModelCheckpoint):
    def on_epoch_end(self, epoch, logs=None):
        # Save only after epoch 100
        if epoch >= 99:
            super().on_epoch_end(epoch, logs)



def plot_training_history(history, fold):
    epochs_range = range(1, len(history.history['loss']) + 1)

    # Plot Loss
    plt.figure(figsize=(8, 4))
    plt.plot(epochs_range, history.history['loss'], 'b', label='Training Loss')
    plt.plot(epochs_range, history.history['val_loss'], 'r', label='Validation Loss')
    plt.title(f'Training and Validation Loss for Fold {fold + 1}')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Plot Accuracy
    plt.figure(figsize=(8, 4))
    plt.plot(epochs_range, history.history['accuracy'], 'b', label='Training Accuracy')
    plt.plot(epochs_range, history.history['val_accuracy'], 'r', label='Validation Accuracy')
    plt.title(f'Training and Validation Accuracy for Fold {fold + 1}')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def construct_report(a, b, c):
    class_report = classification_report(a, b, target_names=['Normal', 'Cataract', 'Glaucoma'])
    #fold_classification_reports.append(class_report)

    agg_class_report = classification_report(a, c, target_names=['Normal', 'Cataract', 'Glaucoma'])
    #agg_fold_classification_reports.append(agg_class_report)

    cm = confusion_matrix(a, b)
    #fold_confusion_matrices.append(cm)
    
    agg_cm = confusion_matrix(a,c)
    #agg_fold_confusion_matrices.append(agg_cm)

    return class_report, agg_class_report, cm, agg_cm


def plot_confusion_matrices(matrix, fold_idx, prefix):
        cmdisp = ConfusionMatrixDisplay(confusion_matrix= matrix, display_labels=['Normal', 'Cataract', 'Glaucoma'])
        fig, ax = plt.subplots(figsize=(5, 5))
        cmdisp.plot(include_values=True, cmap="viridis", ax=ax, xticks_rotation="vertical")
        title = f"{prefix + ' ' if prefix else ''}Confusion Matrix for Fold {fold_idx+1}"
        plt.title(title)
        plt.show()


def compute_macro_auc(y_val_cat, y_val_pred_prob):
    fpr = {}
    tpr = {}
    roc_auc = {}
    for i in range(3):  # Number of classes
        fpr[i], tpr[i], _ = roc_curve(y_val_cat[:, i], y_val_pred_prob[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
        #class_roc_aucs[i].append(roc_auc[i])  # Store per-class AUCs

    # Compute macro-average AUC
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(3)]))
    mean_tpr = np.zeros_like(all_fpr)
    
    for i in range(3):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    
    mean_tpr /= 3
    macro_auc = auc(all_fpr, mean_tpr)
    # fold_roc_aucs.append(macro_auc)
    return fpr, tpr, roc_auc, macro_auc

def compute_agg_macro_auc(y_val_cat, agg_y_val_pred_prob):
    agg_fpr = {}
    agg_tpr = {}
    agg_roc_auc = {}
    for i in range(3):  # Number of classes
        agg_fpr[i], agg_tpr[i], _ = roc_curve(y_val_cat[:, i], agg_y_val_pred_prob[:, i])
        agg_roc_auc[i] = auc(agg_fpr[i], agg_tpr[i])  # The AUC for each class
    
    # Compute macro-average AUC
    agg_all_fpr = np.unique(np.concatenate([agg_fpr[i] for i in range(3)]))
    agg_mean_tpr = np.zeros_like(agg_all_fpr)
    for i in range(3):
        agg_mean_tpr += np.interp(agg_all_fpr, agg_fpr[i], agg_tpr[i])  # Interpolate TPR for all FPRs
    agg_mean_tpr /= 3  # Calculate the average TPRs
    agg_macro_auc = auc(agg_all_fpr, agg_mean_tpr)  # Macro AUC
    # agg_fold_roc_aucs.append(agg_macro_auc)
    return agg_fpr, agg_tpr, agg_roc_auc, agg_macro_auc


def plot_roc_curves(fpr, tpr, roc_auc, macro_auc, fold, prefix):
    plt.figure(figsize=(8, 6))
    colors = ['blue', 'green', 'red']
    for i, color in enumerate(colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=2, label=f"Class {i} (AUC = {roc_auc[i]:.2f})")
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label="Chance")  # Diagonal line
    title = f"ROC Curve for {prefix or f'Fold {fold+1}'}"
    plt.title(title)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.grid()
    plt.show()


def run_cross_validation(X_train_val, y_train_val, labels, checkpoint_dir, averaged_models, n_splits=5):
    # Arrays to store metrics across folds
    fold_accuracies = []
    fold_classification_reports = []
    fold_confusion_matrices = []

    agg_fold_accuracies = []
    agg_fold_classification_reports = []
    agg_fold_confusion_matrices = []

    fold_roc_aucs = []
    agg_fold_roc_aucs = []
    class_roc_aucs = {0: [], 1: [], 2: []}    
    
    
    kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=142)

    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X_train_val, y_train_val)):
        print(f"\nStarting Fold {fold + 1}...")
        
        # Split data into training and validation for this fold
        X_train, X_val = X_train_val[train_idx], X_train_val[val_idx]  # Use X_train_val
        y_train, y_val = y_train_val[train_idx], y_train_val[val_idx]  # Use y_train_val

        print("Training label distribution:", np.bincount(y_train))
        print("Validation label distribution:", np.bincount(y_val))

        X_train, y_train = augment_training_data_to_target(
            X_train,
            y_train,
            target_count=None,
            seed=RANDOM_STATE + fold
        )

        print("Training label distribution after augmentation:", np.bincount(y_train))
        print("Validation label distribution remains unchanged:", np.bincount(y_val))
        

        print(f"Fold {fold + 1}")
        print("Train indices:", train_idx[:10]) 
        print("Validation indices:", val_idx[:10])

        # One-hot encode labels
        y_train_cat = to_categorical(y_train, num_classes=3)
        y_val_cat = to_categorical(y_val, num_classes=3)

        # establishing class weights to address and hidden class bias per fold
        class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
        class_weight_dict = dict(enumerate(class_weights))
        print(class_weight_dict)

        model = construct_model_architecture()
        
        checkpoint_callback = ConditionalCheckpoint(
            filepath=os.path.join(checkpoint_dir, f"fold{fold}_epoch{{epoch:03d}}.weights.h5"),
            save_weights_only=True,
            save_best_only=False,
            verbose=1,
            save_freq='epoch'
        )

        history = model.fit(
            X_train, y_train_cat,
            validation_data=(X_val, y_val_cat),
            batch_size = 48,
            epochs = 200,
            shuffle=True,
            class_weight=class_weight_dict, # Class weights are set to be equal among the classes
            callbacks=[checkpoint_callback]
        )

        plot_training_history(history, fold)
        aggregation_model, mean_accuracy_top_epochs, val_accuracy = aggregate_top_models(model, history, fold, checkpoint_dir, averaged_models, top_k=10, start_epoch=100)
        agg_fold_accuracies.append(mean_accuracy_top_epochs)
        fold_accuracies.append(val_accuracy)

        y_val_pred_prob = model.predict(X_val)
        y_val_pred = y_val_pred_prob.argmax(axis=1)

        # Predict on aggregated validation set
        agg_y_val_pred_prob = aggregation_model.predict(X_val)
        agg_y_val_pred = agg_y_val_pred_prob.argmax(axis=1)

        # ===== Classification Report
        # Compute classification report

        class_report, agg_class_report, cm, agg_cm = construct_report(y_val, y_val_pred, agg_y_val_pred)

        fold_classification_reports.append(class_report)
        agg_fold_classification_reports.append(agg_class_report)
        fold_confusion_matrices.append(cm)
        agg_fold_confusion_matrices.append(agg_cm)

    
        # Plot confusion matrix for this fold
        plot_confusion_matrices(cm, fold, "")
        plot_confusion_matrices(agg_cm, fold, "Aggregated")

        # Fold-level summary
        fpr, tpr, roc_auc, macro_auc = compute_macro_auc(y_val_cat, y_val_pred_prob)
        
        # Fold-level summary
        fold_roc_aucs.append(macro_auc)

        # Class-level detail
        for class_idx, auc_value in roc_auc.items():
            class_roc_aucs[class_idx].append(auc_value)


        plot_roc_curves(fpr, tpr, roc_auc, macro_auc, fold, prefix = "")
        
        # Compute AUC (Aggregated Model)
        agg_fpr, agg_tpr, agg_roc_auc, agg_macro_auc = compute_agg_macro_auc(y_val_cat, agg_y_val_pred_prob)
        agg_fold_roc_aucs.append(agg_macro_auc)

        plot_roc_curves(agg_fpr, agg_tpr, agg_roc_auc, agg_macro_auc, fold, prefix="Averaged Fold Model")

        ## == Need to print out outputs per fold == ##
        print("\n=== Cross-Validation Summary ===")
        print(f"Normal Model: Average Validation Accuracy: {np.mean(fold_accuracies):.4f} ± {np.std(fold_accuracies):.4f}")
        print(f"Averaged Model: Average Validation Accuracy: {np.mean(agg_fold_accuracies):.4f} ± {np.std(agg_fold_accuracies):.4f}")

        print(f"Normal Model: Average Macro-AUC: {np.mean(fold_roc_aucs):.4f} ± {np.std(fold_roc_aucs):.4f}")
        print(f"Averaged Model: Average Macro-AUC: {np.mean(agg_fold_roc_aucs):.4f} ± {np.std(agg_fold_roc_aucs):.4f}")


        # Print classification reports for each fold and the correct Macro-AUC for each fold
        print("Model Classification and Macro-AUC for Normal models")
        for report_fold, report in enumerate(fold_classification_reports, start=1):
            print(f"\n Normal Model: Classification Report for Fold {report_fold}:\n{report}")
            
            print(f"Normal Model: Macro-AUC for Fold {report_fold}: {fold_roc_aucs[report_fold - 1]:.4f}")

        # Print aggreagated model classification reports for each fold and the correct Macro-AUC for each fold
        print("Model Classification and Macro-AUC for Aggregated models")
        for a_fold, a_report in enumerate(agg_fold_classification_reports, start=1):
            print(f"\n Averaged Model: Classification Report for Fold {a_fold}:\n{a_report}")
            
            print(f"Averaged Model: Macro-AUC for Fold {a_fold}: {agg_fold_roc_aucs[a_fold - 1]:.4f}")

    return {
        "fold_accuracies": fold_accuracies,
        "fold_classification_reports": fold_classification_reports,
        "fold_confusion_matrices": fold_confusion_matrices,
        "agg_fold_accuracies": agg_fold_accuracies,
        "agg_fold_classification_reports": agg_fold_classification_reports,
        "agg_fold_confusion_matrices": agg_fold_confusion_matrices,
        "fold_roc_aucs": fold_roc_aucs,
        "agg_fold_roc_aucs": agg_fold_roc_aucs,
        "class_roc_aucs": class_roc_aucs,
    }





    






