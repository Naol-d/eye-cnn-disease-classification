# evaluate_ensembl_averaging.py

import os
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

from tensorflow.keras.models import Sequential

import numpy as np
import matplotlib.pyplot as plt


def construct_ensemble_report(a, b, target_names, fold_idx, prefix, n_models):
    report = classification_report(a, b, target_names=target_names)
    ensembl_cm = confusion_matrix(a, b)

    ensembl_cmdisp = ConfusionMatrixDisplay(confusion_matrix=ensembl_cm, display_labels=target_names)
    fig, ax = plt.subplots(figsize=(5, 5))
    ensembl_cmdisp.plot(include_values=True, cmap="viridis", ax=ax, xticks_rotation= "vertical")
    title = (f"Confusion Matrix for Fold {fold_idx+1}" if str(prefix) == "0" else f"Confusion Matrix of averaged Prediction of all Models{f' ({n_models} models)' if n_models else ''}")
    plt.title(title)
    plt.show()
    return report

def compute_auc_roc(y_test, y_predicted_probability, fold_idx, prefix, n_models):
    fpr = {}
    tpr = {}
    roc_auc = {}
    y_test_binarized = label_binarize(y_test, classes=[0, 1, 2])
    for i in range(3):  
        fpr[i], tpr[i], _ = roc_curve(y_test_binarized[:, i], y_predicted_probability[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # Compute macro-average ROC curve and AUC
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(3)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(3):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= 3
    macro_auc = auc(all_fpr, mean_tpr)

    # Plot ROC curves
    plt.figure(figsize=(8, 6))
    colors = ['blue', 'green', 'red']
    for i, color in enumerate(colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=2, label=f"Class {i} (AUC = {roc_auc[i]:.2f})")
    plt.plot(all_fpr, mean_tpr, color='purple', linestyle='--', lw=2, label=f"Macro-Average (AUC = {macro_auc:.2f})")
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label="Chance")
    title = (f"ROC Curves for Fold {fold_idx+1}" if str(prefix) == "0" else f"ROC Curves for Ensemble Averaged Model{f' ({n_models} models)' if n_models else ''}")
    plt.title(title)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.grid()
    plt.show()

    return roc_auc, macro_auc


def evaluate_ensemble_from_weights(X_test, y_test, model_number, model, averaged_models):

    # Initialising the list to store probabilties for each fold
    all_fold_probabilities = []

    # Loop through fold models
    for fold in range(model_number):
        print(f"Evaluating Fold {fold + 1} model on the unseen test set...")

        # Load the averaged model for the fold
        model_path = os.path.join(averaged_models, f"fold{fold}_averaged_model.weights.h5")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Missing averaged model weights: {model_path}")


        temp_model = Sequential.from_config(model.get_config())
        temp_model.load_weights(model_path)

        # Predictions are made on the unseen testset 
        y_predicted_probability = temp_model.predict(X_test)
        y_predictions = y_predicted_probability.argmax(axis=1)

        all_fold_probabilities.append(y_predicted_probability)
        
        # The metrics and reports are generated (Classification Report and Confusion Matrix)
        report = construct_ensemble_report(y_test, y_predictions, ['Normal', 'Cataract', 'Glaucoma'], fold, 0, model_number)
        roc_auc, macro_auc = compute_auc_roc(y_test, y_predicted_probability, fold, 0, model_number)

        # Print results for this fold
        print(f"Classification Report for Fold {fold + 1}:")
        print(report)
        print(f"ROC AUC for Fold {fold + 1}: {roc_auc}")
        print("-" * 50)

    # ========================= Now compute the averages prediction to get an final confusion matrix, classifcation report and AUC/ROC curve

    print("The averaged predictions for all folds: ")

    # Now create an average probabilties from all of the fold models to get 
    average_probabilities = np.mean(all_fold_probabilities, axis=0)
    y_ensemble_predictions = average_probabilities.argmax(axis=1)

    
    completed_report = construct_ensemble_report(y_test, y_ensemble_predictions, ['Normal', 'Cataract', 'Glaucoma'], fold, 1, model_number)
    completed_roc_auc, completed_macro_auc = compute_auc_roc(y_test, average_probabilities, fold, 1, model_number)

    # Print final ensemble results
    print("\nFinal Ensemble Averaged Model Results:")
    print("Classification Report:")
    print(completed_report)
    print("ROC AUC Scores:", completed_roc_auc)
    print(f"Macro-Average AUC: {completed_macro_auc:.2f}")

    return {
        "average_probabilities": average_probabilities,
        "ensemble_predictions": y_ensemble_predictions,
        "ensemble_report": completed_report,
        "ensemble_roc_auc": completed_roc_auc,
        "ensemble_macro_auc": completed_macro_auc,
    }