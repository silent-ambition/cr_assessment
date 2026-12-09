import pandas as pd
import numpy as np
import yaml
import json
from pathlib import Path


class DataLayer:
    def __init__(self, config_path="config.yaml"):
        with open(config_path, "r") as f:
            self.cfg = yaml.safe_load(f)
        self.seed = self.cfg["seed"]
        self.base_dir = Path(__file__).parent.parent.parent

    # LENDING CLUB BRANCH (Cross-Sectional)
    def load_lending_club(self) -> pd.DataFrame:
        print("Loading Lending Club data...")

        # Load only neccessary rows to save memory
        df = pd.read_csv(self.base_dir / self.cfg["lendingclub"]["raw_path"], low_memory=False, nrows=350000)

        # 1. Filter by loan status (only charged off or fully paid)
        valid_status = ["Charged Off", "Fully Paid", "Default"]
        df = df[df["loan_status"].isin(valid_status)].copy()

        # 2. Define Target (1 = Default, 0 = Fully Paid)
        df["target"] = df["loan_status"].apply(lambda x: 1 if x in ["Charged Off", "Default"] else 0)

        # 3. Drop unnecessary (Leakage) columns
        df = df.drop(columns=self.cfg["lendingclub"]["drop_cols"], errors='ignore')

        # 4. Handles Dates for chronological splitting
        df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")

        # 5. Basic cleaning
        df['term'] = df['term'].str.replace(' months', '').astype(int)
        df['emp_length'] = df['emp_length'].str.extract(r'(\d+)').astype(float)
        df['emp_length'] = df['emp_length'].fillna(0) # Handle '< 1 year' and 'NaN'

        # 6. Feature engineering (Cross-Sectional)
        df['loan_to_income'] = df['loan_amnt'] / df['annual_inc'].replace(0, np.nan)
        df['installment_to_income'] = df['installment'] / df['annual_inc'].replace(0, np.nan)
        df['credit_utilization'] = df['revol_bal'] / (df['revol_bal'] + df['total_rev_hi_lim']).replace(0, np.nan)

        return df

    def chronological_split(self, df: pd.DataFrame, date_col: str = 'issue_d'):
        """Splits LendingClub data 70/15/15 based on issue.d"""
        df = df.sort_values(date_col).reset_index(drop=True)
        n = len(df)
        train_end = int(n * 0.7)
        val_end = int(n * 0.85)
        
        train = df.iloc[:train_end]
        val = df.iloc[train_end:val_end]
        test = df.iloc[val_end:]
        
        return train, val, test

    # CREFORGE BRANCH (Timeporal Panel)
    def load_creforge(self) -> pd.DataFrame:
        print("-" * 60)
        print("Loading Creforge data...")
        base_path = self.base_dir / self.cfg["creforge"]["raw_path"]

        # Load parquet chunks
        df = pd.read_parquet(base_path, engine="pyarrow")
        
        # Ensure dates are parsed correctly
        df['as_of_month'] = pd.to_datetime(df['as_of_month'])
        
        # Sort for temporal operations
        df = df.sort_values(by=['account_id', 'as_of_month']).reset_index(drop=True)
        return df

    def create_creforge_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Since balance/amount_paid are missing, we calculate:
        1. Arrears severity over windows
        2. Status transition frequencies (delinquency entry)
        3. Zero-denominator safe aggregations
        """
        print("Calculating creforge rolling features...")
        
        # Create numerical flag for delinquency
        df['is_delinquent'] = (df['status'] == 'delinquent').astype(int)
        
        # Group by account_id
        grouped = df.groupby('account_id', group_keys=False)
        
        # We need to shift(1) to ensure we ONLY use data strictly BEFORE the current month
        # for prediction. 
        
        features = []
        for window in [3, 6, 12]:
            # Max arrears in the PREVIOUS N months (excluding current month)
            max_arr = grouped['months_in_arrears'].apply(
                lambda x: x.shift(1).rolling(window=window, min_periods=1).max()
            ).reset_index(level=0, drop=True)
            
            # Count of delinquent months in the PREVIOUS N months
            n_delinq = grouped['is_delinquent'].apply(
                lambda x: x.shift(1).rolling(window=window, min_periods=1).sum()
            ).reset_index(level=0, drop=True)
            
            # Observation count (to handle "insufficient-history")
            obs_count = grouped['is_delinquent'].apply(
                lambda x: x.shift(1).rolling(window=window, min_periods=1).count()
            ).reset_index(level=0, drop=True)
            
            df[f'max_arrears_{window}m'] = max_arr
            df[f'n_delinq_{window}m'] = n_delinq
            df[f'obs_{window}m'] = obs_count

        # Cumulative features (Lifetime)
        df['has_ever_delinquent'] = grouped['is_delinquent'].apply(
            lambda x: x.shift(1).cumsum() > 0
        ).astype(int).reset_index(level=0, drop=True)
        
        # Fill NaNs created by shift (first row per account has no history)
        df = df.fillna({col: 0 for col in df.columns if 'arrears' in col or 'delinq' in col or 'obs_' in col})
        
        return df

    def define_creforge_target(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Defines Target: 1 if the account defaults WITHIN the next 6 months.
        Default = months_in_arrears >= 90 (per manifest Basel IRB standard).
        """
        print("Defining creforge target variable...")
        # Flag if currently defaulted
        df['is_default_now'] = ((df['months_in_arrears'] >= 3) | (df['status'] == 'delinquent')).astype(int)
        
        # Look ahead 6 months to define the target for the current month
        # If any month in the next 6 months is default, target=1
        df['target'] = (
            df.groupby('account_id')['is_default_now']
            .transform(lambda x: x.shift(-1).rolling(window=6, min_periods=1).max())
        )
        
        # Drop rows where future is unknown (end of dataset)
        df = df.dropna(subset=['target'])
        df['target'] = df['target'].astype(int)
        
        # Drop the temporary flag
        df = df.drop(columns=['is_default_now'])
        
        return df

    def prepare_creforge_for_modeling(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Drops raw text/categorical columns not usable by default in tree models
        without encoding, and handles insufficient history.
        """
        # Drop rows with insufficient history for the shortest window (3 months)
        df = df[df['obs_3m'] >= self.cfg["creforge"]["min_history_months"]].copy()
        
        # Map status to numeric for modeling (current=0, delinquent=1, closed=2)
        status_map = {'current': 0, 'delinquent': 1, 'closed': 2}
        df['status_encoded'] = df['status'].map(status_map)
        
        # Select final feature columns
        feature_cols = [
            'months_in_arrears', 'status_encoded',
            'max_arrears_3m', 'n_delinq_3m', 'obs_3m',
            'max_arrears_6m', 'n_delinq_6m', 'obs_6m',
            'max_arrears_12m', 'n_delinq_12m', 'obs_12m',
            'has_ever_delinquent'
        ]
        
        # Keep only what we need + target + identifiers for tracking
        final_cols = ['account_id', 'as_of_month', 'target'] + feature_cols
        return df[final_cols]

if __name__ == "__main__":
    # Example execution
    dl = DataLayer()
    
    # LendingClub execution
    lc_df = dl.load_lending_club()
    lc_train, lc_val, lc_test = dl.chronological_split(lc_df)
    print(f"LC Train: {lc_train.shape}, Val: {lc_val.shape}, Test: {lc_test.shape}")
    
    # Creforge execution
    cf_df = dl.load_creforge()
    cf_df = dl.create_creforge_rolling_features(cf_df)
    cf_df = dl.define_creforge_target(cf_df)
    cf_modeling_df = dl.prepare_creforge_for_modeling(cf_df)
    print(f"Creforge modeling data shape: {cf_modeling_df.shape}")
    print(cf_modeling_df.head())


