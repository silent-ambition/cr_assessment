import pandas as pd
from src.risk.risk_scoring import CreditRiskScorer

class CustomerMonitor:
    def __init__(self, creforge_model_path="models/Creforge_lightgbm.txt"):
        import lightgbm as lgb
        self.creforge_model = CreditRiskScorer(creforge_model_path)
        self.scorer = CreditRiskScorer()
        self.features = [
            'months_in_arrears', 'status_encoded',
            'max_arrears_3m', 'n_delinq_3m', 'obs_3m',
            'max_arrears_6m', 'n_delinq_6m', 'obs_6m',
            'max_arrears_12m', 'n_delinq_12m', 'obs_12m',
            'has_ever_delinquent'
        ]

    def get_eligibility_timeline(self, customer_df, threshold_score=0.7):
        """
        Takes a single customer's historical dataframe, sorted by month.
        Returns a timeline of eligibility status changes.
        """
        timeline = []

        for idx, row in customer_df.iterrows():
            # 1. Check for insufficient history
            if row['obs_3m'] < 3:
                status = "insufficient-history"
                score = None
                prob = None
            else:
                # 2. Predict
                x = pd.DataFrame([row[self.features]])
                prob = self.model.predict(x)[0]

                # 3. Score
                score = self.scorer.generate_risk_scores(prob)

                # 4. Evaluate
                status = self.scorer.evaluate_eligibility(score, threshold_score)

            timeline.append({
                'as_of_month': row['as_of_month'],
                'risk_score': score,
                'default_prob': prob,
                'eligibility_status': status,
                'max_arrears_3m': row['max_arrears_3m']
            })

        
        
        return pd.DataFrame(timeline)