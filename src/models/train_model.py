import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix
)
import joblib
import time
import os
import gc
from src.data.preprocessing import DataLayer
from src.evaluation.visualizations import plot_evaluation_curves, plot_confusion_matrix, plot_feature_importance
from rich import print

def evaluate_model(y_true, y_pred_proba, threshold=0.5):
    y_pred = (y_pred_proba >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    # Credit specific metrics
    false_approval_rate = fp / (fp + tn) if (fp + tn) > 0 else 0

    return {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall': recall_score(y_true, y_pred, zero_division=0),
        'F1': f1_score(y_true, y_pred, zero_division=0),
        'ROC-AUC': roc_auc_score(y_true, y_pred_proba),
        'PR-AUC': average_precision_score(y_true, y_pred_proba),
        'Brier Score': brier_score_loss(y_true, y_pred_proba),
        'False Approval Rate': false_approval_rate
    }

def train_and_evaluate(dataset_name, train_df, val_df, test_df, feature_cols, target_col='target'):
    print(f"\n{'='*60}")
    print(f"[blue]Training on {dataset_name} Data[/blue]")
    print(f"{'='*60}")

    x_train, y_train = train_df[feature_cols], train_df[target_col]
    x_val, y_val = val_df[feature_cols], val_df[target_col]
    x_test, y_test = test_df[feature_cols], test_df[target_col]

    # Check class imbalance
    pos_weight = (len(y_train) - y_train.sum()) / y_train.sum()
    print(f"Class Imbalance (neg/pos): {pos_weight:.2f}")

    # 1. LightGBM
    print("\n[green]Training LightGBM...[/green]")
    lgb_params = {
        'objective': 'binary',
        'boosting_type': 'gbdt',
        'n_estimators': 200,
        'learning_rate': 0.05,
        'num_leaves': 15,
        'max_depth': 5,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'scale_pos_weight': pos_weight, # Handle imbalance
        'random_state': 42,
        'n_jobs': -1,
        'verbose': -1
    }

    start_time = time.time()
    lgb_model = lgb.LGBMClassifier(**lgb_params)
    lgb_model.fit(
        x_train, y_train,
        eval_set=[(x_val, y_val)],
        eval_metric='aucpr',
        callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)]
    )
    lgb_time = time.time() - start_time

    lgb_preds = lgb_model.predict_proba(x_test)[:, 1]
    lgb_metrics = evaluate_model(y_test, lgb_preds)
    lgb_metrics["Inference Time (s)"] = lgb_time

    # Free memory before Random Forest
    gc.collect()

    # 2. Random Forest
    print("\n[green]Training Random Forest...[/green]")
    rf_params = {
        'n_estimators': 150,
        'max_depth': 10,
        'min_samples_split': 5,
        'min_samples_leaf': 5,
        'max_features': 'sqrt',
        'class_weight': 'balanced',
        'random_state': 42,
        'n_jobs': -1
    }
    
    start_time = time.time()
    rf_model = RandomForestClassifier(**rf_params)
    rf_model.fit(x_train, y_train)
    rf_time = time.time() - start_time
    
    rf_preds = rf_model.predict_proba(x_test)[:, 1]
    rf_metrics = evaluate_model(y_test, rf_preds)
    rf_metrics["Inference Time (s)"] = rf_time
    
    # 3. Comparission
    results = pd.DataFrame({
        "LightGBM": lgb_metrics,
        "Random Forest": rf_metrics
    })

    print(f"\n--- {dataset_name} Results ---")
    print(results.round(4).to_string())

    # Save models
    os.makedirs("models", exist_ok=True)
    lgb_model.booster_.save_model(f"models/{dataset_name}_lightgbm.txt")
    joblib.dump(rf_model, f"models/{dataset_name}_random_forest.joblib")

    return results, lgb_model

if __name__== "__main__":
    dl = DataLayer()

    # 1. LENDING CLUB PIPELINE
    print("-" * 50)
    print("\nLENDING CLUB PIPELINE\n")
    
    print("Loading 25% of lendingClub data (Prevent Memory Error)")
    print("=" * 60)
    lc_df = dl.load_lending_club()
    lc_train, lc_val, lc_test = dl.chronological_split(lc_df)

    # Select a subset for training numerical features for baseline LC model
    lc_features = [
        'loan_amnt', 'int_rate', 'installment', 'annual_inc', 'dti', 'delinq_2yrs', 'fico_range_low', 'fico_range_high', 'open_acc',
        'pub_rec', 'revol_bal', 'revol_util', 'total_acc', 'term', 'loan_to_income', 'installment_to_income', 'credit_utilization'
    ]

    # Drop NaNs for baseline (tree nans can handle some baseline but that keeps it clean)
    lc_train = lc_train.dropna(subset=lc_features)
    lc_val = lc_val.dropna(subset=lc_features)
    lc_test = lc_test.dropna(subset=lc_features)
    
    lc_results, lgb_model = train_and_evaluate(
        "LendingClub", lc_train, lc_val, lc_test, lc_features
    )


    # 2. CREFORGE PIPELINE
    print("\n" + "-" * 50)
    print("\nCREFORGE PIPELINE\n")
    cf_df = dl.load_creforge()
    cf_df = dl.create_creforge_rolling_features(cf_df)
    cf_df = dl.define_creforge_target(cf_df)
    cf_modeling_df = dl.prepare_creforge_for_modeling(cf_df)

    # Time-based split for creforge
    cf_modeling_df = cf_modeling_df.sort_values('as_of_month')
    n = len(cf_modeling_df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)
    
    cf_train = cf_modeling_df.iloc[:train_end]
    cf_val = cf_modeling_df.iloc[train_end:val_end]
    cf_test = cf_modeling_df.iloc[val_end:]
    
    cf_features = [
        'months_in_arrears', 'status_encoded',
        'max_arrears_3m', 'n_delinq_3m', 'obs_3m',
        'max_arrears_6m', 'n_delinq_6m', 'obs_6m',
        'max_arrears_12m', 'n_delinq_12m', 'obs_12m',
        'has_ever_delinquent'
    ]

    cf_results, cf_lgb_model = train_and_evaluate(
        "Creforge", cf_train, cf_val, cf_test, cf_features
    )

    print("\n === DERIVING OPTIMAL THRESHOLDS ===")
    from src.risk.risk_scoring import CreditRiskScorer
    
    scorer = CreditRiskScorer()
    
    # 1. LendingClub Threshold (Validation Set)
    # We need the probability predictions on the validation set
    lc_val_probs = lgb_model.predict_proba(lc_val[lc_features])[:, 1]
    lc_thresh, lc_f1 = scorer.find_optimal_threshold(lc_val['target'], lc_val_probs, max_false_approval_rate=0.05)

    print(f"[blue]LendingClub Optimal Threshold: {lc_thresh:.4f} (F1: {lc_f1:.4f})[/blue]")

    # 2. Creforge Threshold (Validation Set)
    cf_val_probs = cf_lgb_model.predict_proba(cf_val[cf_features])[:, 1]
    cf_thresh, cf_f1 = scorer.find_optimal_threshold(cf_val['target'], cf_val_probs, max_false_approval_rate=0.05)

    print(f"[blue]Creforge Optimal Threshold: {cf_thresh:.4f} (F1: {cf_f1:.4f})[/blue]")

    # Plot evaluation curves (LendingClub test set)
    lc_test_probs = lgb_model.predict_proba(lc_test[lc_features])[:, 1]
    lc_preds_bin = (lc_test_probs >= lc_thresh).astype(int)
    plot_evaluation_curves(lc_test['target'], lc_test_probs, "LightGBM", "LendingClub")
    plot_confusion_matrix(lc_test['target'], lc_preds_bin, "LightGBM", "LendingClub")
    plot_feature_importance(lgb_model, lc_features, "LightGBM", "LendingClub")

    # Show sample output for LendingClub test set
    print("\n --- RISK SCORING SAMPLES ---")
    # Using the same model to score
    sample_probs = lgb_model.predict_proba(lc_val[lc_features])[:, 1]
    sample_scores = scorer.generate_risk_scores(sample_probs)

    results_df = pd.DataFrame({
        'Predicted Probability': sample_probs,
        'Risk Score': sample_scores,
        'Risk Category': [scorer.assign_risk_category(s) for s in sample_scores],
        'Eligibility': [scorer.evaluate_eligibility(s, (1-lc_thresh)*100) for s in sample_scores]
    })

    
    cf_test_probs = cf_lgb_model.predict_proba(cf_test[cf_features])[:, 1]
    cf_preds_bin = (cf_test_probs >= cf_thresh).astype(int)
    plot_evaluation_curves(cf_test['target'], cf_test_probs, "LightGBM", "Creforge")
    plot_confusion_matrix(cf_test['target'], cf_preds_bin, "LightGBM", "Creforge")
    plot_feature_importance(cf_lgb_model, cf_features, "LightGBM", "Creforge")

    print(results_df.head(10).to_string())


