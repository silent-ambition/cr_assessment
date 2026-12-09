import pandas as pd
import numpy as np
import lightgbm as lgb
import joblib
from sklearn.metrics import precision_recall_curve
import os

class CreditRiskScorer:
    def __init__(self):
        # Load trained models
        self.lgb_lc = lgb.Booster(model_file="models/LendingClub_lightgbm.txt")
        self.lgb_cf = lgb.Booster(model_file="models/Creforge_lightgbm.txt")
        
    def find_optimal_threshold(self, y_true, y_proba, max_false_approval_rate=0.05):
        """
        Finds the threshold that maximizes F1-score while ensuring the 
        False Approval Rate does not exceed the policy limit.
        """
        precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
        
        best_threshold = 0.5
        best_f1 = 0
        
        for i, thresh in enumerate(thresholds):
            # Calculate False Positive Rate (False Approval Rate)
            preds = (y_proba >= thresh).astype(int)
            tn = np.sum((y_true == 0) & (preds == 0))
            fp = np.sum((y_true == 0) & (preds == 1))
            
            far = fp / (fp + tn) if (fp + tn) > 0 else 0
            
            # Only consider thresholds where FAR is below policy limit
            if far <= max_false_approval_rate:
                f1 = 2 * (precisions[i] * recalls[i]) / (precisions[i] + recalls[i]) if (precisions[i] + recalls[i]) > 0 else 0
                if f1 > best_f1:
                    best_f1 = f1
                    best_threshold = thresh
                    
        return best_threshold, best_f1

    def generate_risk_scores(self, y_proba):
        """
        Risk Score = (1 - Predicted Default Probability) * 100
        """
        return (1 - y_proba) * 100

    def assign_risk_category(self, risk_score):
        """
        Policy-based categorization. 
        (Higher score = lower risk = better).
        """
        if risk_score >= 80:
            return "Low Risk"
        elif risk_score >= 60:
            return "Medium Risk"
        elif risk_score >= 40:
            return "High Risk"
        else:
            return "Very High Risk"

    def evaluate_eligibility(self, risk_score, threshold_score):
        """
        Eligibility is determined by the validated threshold.
        """
        if risk_score >= threshold_score:
            return "Eligible"
        else:
            return "Ineligible"