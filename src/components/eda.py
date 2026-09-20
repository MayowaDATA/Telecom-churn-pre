import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

class TelcoEDA:
    def __init__(self, data_path="data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv", output_dir="reports/figures"):
        self.data_path = data_path
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.df = pd.read_csv(self.data_path)
        self._prepare_data()

    def _prepare_data(self):
        self.df['TotalCharges'] = pd.to_numeric(self.df['TotalCharges'].astype(str).str.strip(), errors='coerce')
        self.df['TotalCharges'] = self.df['TotalCharges'].fillna(0.0)

    def print_data_overview(self):
        print("\n" + "="*60)
        print("PHASE 1: DATA UNDERSTANDING & STATISTICAL OVERVIEW")
        print("="*60)
        print(f"Dataset Shape: {self.df.shape[0]} rows, {self.df.shape[1]} columns")
        
        print("\nMissing Values:")
        null_counts = self.df.isnull().sum()
        print(null_counts[null_counts > 0] if (null_counts > 0).any() else "No missing values found.")
        
        print("\nData Types:")
        print(self.df.dtypes)
        
        print("\nTarget Variable (Churn) Distribution:")
        print(self.df['Churn'].value_counts(normalize=True) * 100)
        print("="*60 + "\n")

    def generate_churn_analysis_plots(self):
        print("[INFO] Generating EDA plots...")
        sns.set_theme(style="whitegrid")

        # 1. Churn Distribution
        plt.figure(figsize=(6, 4))
        sns.countplot(data=self.df, x='Churn', palette='Set2')
        plt.title("Overall Churn Distribution")
        plt.savefig(os.path.join(self.output_dir, "churn_distribution.png"), bbox_inches='tight')
        plt.close()

        # 2. Churn by Contract & Internet Service
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        sns.countplot(data=self.df, x='Contract', hue='Churn', ax=axes[0], palette='coolwarm')
        axes[0].set_title("Churn by Contract Type")
        sns.countplot(data=self.df, x='InternetService', hue='Churn', ax=axes[1], palette='coolwarm')
        axes[1].set_title("Churn by Internet Service")
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "churn_by_contract_and_internet.png"), bbox_inches='tight')
        plt.close()

        # 3. Tenure Distribution by Churn
        plt.figure(figsize=(8, 5))
        sns.kdeplot(data=self.df, x='tenure', hue='Churn', fill=True, common_norm=False, palette='seismic')
        plt.title("Tenure Density: Churn vs Retained")
        plt.savefig(os.path.join(self.output_dir, "tenure_kde.png"), bbox_inches='tight')
        plt.close()

        # 4. Correlation Matrix
        plt.figure(figsize=(7, 5))
        numeric_cols = self.df.select_dtypes(include=['number']).columns
        sns.heatmap(self.df[numeric_cols].corr(), annot=True, cmap="Blues", fmt=".2f")
        plt.title("Correlation Matrix (Numeric Features)")
        plt.savefig(os.path.join(self.output_dir, "numeric_correlation.png"), bbox_inches='tight')
        plt.close()

        print(f"[INFO] Plots saved successfully inside: {self.output_dir}/\n")

    def run_all(self):
        self.print_data_overview()
        self.generate_churn_analysis_plots()

if __name__ == "__main__":
    eda = TelcoEDA()
    eda.run_all()