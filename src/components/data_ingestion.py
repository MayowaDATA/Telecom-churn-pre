import os
import pandas as pd
from sklearn.model_selection import train_test_split

class DataIngestion:
    def __init__(self, raw_data_path="data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"):
        self.raw_data_path = raw_data_path
        self.processed_dir = "data/processed"

    def initiate_data_ingestion(self):
        print("\n" + "="*50)
        print("[INFO] Starting Data Ingestion...")
        print("="*50)
        
        if not os.path.exists(self.raw_data_path):
            raise FileNotFoundError(f"Raw data file not found at {self.raw_data_path}")
            
        df = pd.read_csv(self.raw_data_path)
        print(f"[INFO] Loaded raw dataset with shape: {df.shape}")

        # Correct whitespace/blank entries in TotalCharges
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'].astype(str).str.strip(), errors='coerce')
        df['TotalCharges'] = df['TotalCharges'].fillna(0.0)

        os.makedirs(self.processed_dir, exist_ok=True)

        # Stratified train-test split on Churn target
        train_set, test_set = train_test_split(
            df, test_size=0.2, random_state=42, stratify=df['Churn']
        )

        train_path = os.path.join(self.processed_dir, "train.csv")
        test_path = os.path.join(self.processed_dir, "test.csv")

        train_set.to_csv(train_path, index=False)
        test_set.to_csv(test_path, index=False)

        print(f"[INFO] Ingestion complete.")
        print(f"       -> Train saved: {train_path} ({train_set.shape})")
        print(f"       -> Test saved:  {test_path} ({test_set.shape})")
        print("="*50 + "\n")
        
        return train_path, test_path

if __name__ == "__main__":
    ingestion = DataIngestion()
    ingestion.initiate_data_ingestion()