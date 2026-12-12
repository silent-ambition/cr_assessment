import pandas as pd
from src.risk.risk_scoring import CreditRiskScorer
from rich import print

class CustomerMonitor:
    def __init__(self, creforge_model_path="models/Creforge_lightgbm.txt"):
        import lightgbm as lgb
        self.creforge_model = lgb.Booster(model_file=creforge_model_path)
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
        Note: threshold score is (1 - 0.8120) * 100 = 18.8
        """
        timeline = []

        for idx, row in customer_df.iterrows():
            # 1. Check for insufficient history
            if row['obs_3m'] < 3:
                status = "insufficient-history"
                score = None
                prob = None
            else:
                # 2. Predict default probability
                x = pd.DataFrame([row[self.features]])
                prob = self.creforge_model.predict(x)[0]

                # 3. Score
                score = self.scorer.generate_risk_scores(prob)

                # 4. Evaluate based on policy threshold
                status = self.scorer.evaluate_eligibility(score, threshold_score)

            timeline.append({
                'as_of_month': row['as_of_month'],
                'risk_score': score,
                'default_prob': prob,
                'eligibility_status': status,
                'max_arrears_3m': row['max_arrears_3m']
            })

        
        
        return pd.DataFrame(timeline)

if __name__ == "__main__":
    # --- Demonstration script ---
    # Load prepared creforge data
    from src.data.preprocessing import DataLayer
    dl = DataLayer()
    print("Loading Creforge data for monitoring demo...")
    creforge_data = dl.load_creforge()
    
    cf_df = dl.load_creforge()
    cf_df = dl.create_creforge_rolling_features(cf_df)
    cf_df = dl.define_creforge_target(cf_df)
    cf_modeling_df = dl.prepare_creforge_for_modeling(cf_df)


    # Find a customer who has a mix of current and delinquent months
    print("[green]Finding a customer with historical delinquency transitions...[/green]")
    
    # We group by account and check if they have both delinquent and current status
    account_groups = cf_modeling_df.groupby('account_id')['status_encoded'].nunique()
    multi_state_accounts = account_groups[account_groups > 1].index

    if len(multi_state_accounts) > 0:
        # Pick the first one that has enough history
        target_account = multi_state_accounts[0]
        customer_history = cf_modeling_df[cf_modeling_df['account_id'] == target_account].copy()

        # Sort by month
        customer_history = customer_history.sort_values('as_of_month')

        print(f"\nGenerating Eligibility Timeline for Account: {target_account}")

        monitor = CustomerMonitor()
        timeline = monitor.get_eligibility_timeline(customer_history)

        print(timeline.to_string(index=False))
    else:
        print("No accounts with varying states found in the sample.")


    