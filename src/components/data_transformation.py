import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

class DataTransformation:
    def __init__(self, train_path="data/processed/train.csv", test_path="data/processed/test.csv"):
        self.train_path = train_path
        self.test_path = test_path
        self.preprocessor_path = "models/preprocessor.pkl"

    def get_data_transformer_object(self, X_train: pd.DataFrame):
        """Creates and returns the ColumnTransformer pipeline."""
        num_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
        cat_features = [col for col in X_train.columns if col not in num_features]

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), num_features),
                ("cat", OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False), cat_features)
            ]
        )
        return preprocessor

    def initiate_data_transformation(self):
        print("\n" + "="*55)
        print("[INFO] Phase 4 & 8: Initiating Data Transformation & Serialization")
        print("="*55)

        if not os.path.exists(self.train_path) or not os.path.exists(self.test_path):
            raise FileNotFoundError(f"Data paths not found. Run ingestion first.")

        train_df = pd.read_csv(self.train_path)
        test_df = pd.read_csv(self.test_path)

        # Drop identifier
        if 'customerID' in train_df.columns:
            train_df.drop(columns=['customerID'], inplace=True)
            test_df.drop(columns=['customerID'], inplace=True)

        target_col = 'Churn'
        X_train = train_df.drop(columns=[target_col])
        y_train = train_df[target_col].map({'Yes': 1, 'No': 0})

        X_test = test_df.drop(columns=[target_col])
        y_test = test_df[target_col].map({'Yes': 1, 'No': 0})

        # Build and fit preprocessor
        preprocessor = self.get_data_transformer_object(X_train)

        print("[INFO] Fitting ColumnTransformer on X_train...")
        X_train_arr = preprocessor.fit_transform(X_train)
        X_test_arr = preprocessor.transform(X_test)

        # Save preprocessor artifact (Phase 8 requirement)
        os.makedirs(os.path.dirname(self.preprocessor_path), exist_ok=True)
        joblib.dump(preprocessor, self.preprocessor_path)
        print(f"[INFO] Preprocessor successfully saved to: {self.preprocessor_path}")

        print(f"[INFO] Transformed X_train shape: {X_train_arr.shape}")
        print(f"[INFO] Transformed X_test shape:  {X_test_arr.shape}")
        print("="*55 + "\n")

        return X_train_arr, y_train.values, X_test_arr, y_test.values

if __name__ == "__main__":
    transformer = DataTransformation()
    transformer.initiate_data_transformation()