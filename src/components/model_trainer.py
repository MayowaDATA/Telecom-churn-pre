import os
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from src.components.data_transformation import DataTransformation

class ModelTrainer:
    def __init__(self, model_save_path="models/model.pkl"):
        self.model_save_path = model_save_path

    def initiate_model_trainer(self, X_train, y_train, X_test, y_test):
        print("\n" + "=" * 60)
        print("PHASE 5 & 6: MODEL DEVELOPMENT, EVALUATION & COMPARISON")
        print("=" * 60)

        candidate_models = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Random Forest": RandomForestClassifier(random_state=42)
        }

        records = []
        for name, model in candidate_models.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]

            records.append({
                "Model": name,
                "Accuracy": round(accuracy_score(y_test, y_pred), 4),
                "Precision": round(precision_score(y_test, y_pred), 4),
                "Recall": round(recall_score(y_test, y_pred), 4),
                "F1-Score": round(f1_score(y_test, y_pred), 4),
                "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4)
            })

        metrics_df = pd.DataFrame(records)
        print(metrics_df.to_string(index=False))

        print("\n" + "=" * 60)
        print("PHASE 7: HYPERPARAMETER TUNING (LOGISTIC REGRESSION)")
        print("=" * 60)

        param_grid = {
            'C': [0.01, 0.1, 1.0, 10.0],
            'penalty': ['l2'],
            'solver': ['lbfgs']
        }

        grid_search = GridSearchCV(
            estimator=LogisticRegression(max_iter=1000, random_state=42),
            param_grid=param_grid,
            cv=5,
            scoring='recall',
            n_jobs=-1
        )
        grid_search.fit(X_train, y_train)

        best_model = grid_search.best_estimator_
        print(f"[INFO] Best Parameters Found: {grid_search.best_params_}")

        best_preds = best_model.predict(X_test)
        best_probs = best_model.predict_proba(X_test)[:, 1]
        print(f"[INFO] Tuned Model Recall on Test Set: {recall_score(y_test, best_preds):.4f}")
        print(f"[INFO] Tuned Model ROC-AUC on Test Set: {roc_auc_score(y_test, best_probs):.4f}")

        # Phase 8: Save Model Artifact
        os.makedirs(os.path.dirname(self.model_save_path), exist_ok=True)
        joblib.dump(best_model, self.model_save_path)
        print(f"[INFO] Final tuned model saved to: {self.model_save_path}")
        print("=" * 60 + "\n")
        return self.model_save_path

if __name__ == "__main__":
    transformer = DataTransformation()
    X_train, y_train, X_test, y_test = transformer.initiate_data_transformation()
    
    trainer = ModelTrainer()
    trainer.initiate_model_trainer(X_train, y_train, X_test, y_test)