import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix
import pandas as pd
import numpy as np
import os

def plot_evaluation_curves(y_true, y_proba, model_name, dataset_name, output_dir="reports/figures" ):
    os.makedirs(output_dir, exist_ok=True)

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f'{model_name} (AUC)')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.title(f'ROC Curve - {dataset_name} ({model_name})')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'roc_curve_{model_name}_{dataset_name}.png'))
    plt.close()

    # PR Curve
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, label=f'{model_name}')
    plt.title(f'Precision-Recall Curve - {dataset_name} ({model_name})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'pr_curve_{model_name}_{dataset_name}.png'))
    plt.close()

def plot_feature_importance(model, features, model_name, dataset_name, output_dir="reports/figures"):
    os.makedirs(output_dir, exist_ok=True)
    
    # Get feature importance
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'feature_importance'):
        importances = model.feature_importance()
    else:
        print(f"Model {model_name} does not have feature importance attribute")
        return
    
    # Create DataFrame
    feature_importance = pd.DataFrame({
        'feature': features,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    # Plot
    plt.figure(figsize=(8, 6))
    sns.barplot(data=feature_importance.head(10), x='importance', y='feature', palette='viridis')
    plt.title(f'Feature Importance - {dataset_name} ({model_name})')
    plt.xlabel('Importance')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'feature_importance_{model_name}_{dataset_name}.png'))
    plt.close()

def plot_confusion_matrix(y_true, y_pred, model_name, dataset_name, output_dir="reports/figures"):
    os.makedirs(output_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Fully Paid', 'Default'], yticklabels=['Fully Paid', 'Default'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'Confusion Matrix - {dataset_name} ({model_name})')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'confusion_matrix_{model_name}_{dataset_name}.png'))
    plt.close()