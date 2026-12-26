# 📡 Telecom Customer Churn Prediction & Retention Intelligence Engine

[![Python Version](https://img.shields.io/badge/Python-3.10%20%7C%203.13-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Streamlit-1.38+-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Cloud Storage](https://img.shields.io/badge/AWS-S3-569A31.svg?logo=amazons3&logoColor=white)](https://aws.amazon.com/s3/)
[![Hosting](https://img.shields.io/badge/AWS-Elastic%20Beanstalk-FF9900.svg?logo=amazonwebservices&logoColor=white)](https://aws.amazon.com/elasticbeanstalk/)
[![Container](https://img.shields.io/badge/Docker-Ready-2496ED.svg?logo=docker&logoColor=white)](https://www.docker.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An enterprise-grade, end-to-end machine learning system designed to predict customer churn risk, isolate key churn drivers, and generate real-time retention interventions for telecommunications service providers.

---

## 🌐 Live Production Application
* **Cloud Platform**: AWS Elastic Beanstalk (Docker on Amazon Linux 2023)
* **Storage Layer**: Amazon S3 Managed Artifact Bucket
* **Live Deployment URL**: [http://telecom-churn-prediction-env.eba-zxerpap6.eu-north-1.elasticbeanstalk.com](http://telecom-churn-prediction-env.eba-zxerpap6.eu-north-1.elasticbeanstalk.com)

---

## 🖥️ Application Interface & Cloud Infrastructure

### AWS Cloud Architecture & Elastic Beanstalk Health
Provisioned as a containerized web service with automated artifact synchronization via AWS S3 and IAM instance profiles.

<p align="center">
  <img src="images/Aws_page.png" alt="AWS Elastic Beanstalk Health Dashboard" width="90%"/>
</p>

### Interactive Telemetry & Demographic Profiling
Real-time customer risk telemetry displaying benchmark churn metrics and baseline demographics capture.

<p align="center">
  <img src="images/Streamlit_Page1.png" alt="Telemetry Metric Cards and Customer Profiling" width="90%"/>
</p>

### Subscribed Services & Telecommunications Fleet Configuration
Feature collection for phone lines, streaming packages, tech support, online security, and internet connectivity types.

<p align="center">
  <img src="images/Streamlit_Page2.png" alt="Subscribed Services Selection" width="90%"/>
</p>

### Billing & Financial Contract Parameters
Input capturing tenure, contract terms (Month-to-Month vs. Annual), billing delivery, payment methods, and charges.

<p align="center">
  <img src="images/Streamlit_Page3.png" alt="Contract and Billing Specifications" width="90%"/>
</p>

### Real-Time Inference & Automated Retention Playbook
Dynamic churn probability assessment, threshold classification, risk drivers, and automated account retention actions.

<p align="center">
  <img src="images/Streamlit_Page4.png" alt="Risk Assessment Summary & Retention Strategy" width="90%"/>
</p>

---

## 📌 Executive Summary & Business Problem
Customer acquisition in telecommunications costs between 5x to 7x more than retention. When customers terminate their contracts without warning, companies sustain recurring revenue losses and high recovery acquisition overhead.

This project delivers:
* **Early Churn Detection**: Identifies at-risk subscribers before service termination occurs.
* **Recall-Optimized Classification**: Optimizes decision boundaries to capture the maximum number of true churners.
* **Prescriptive Retention Recommendations**: Generates tailored operational strategies (contract incentives, support upgrades) based on individual customer indicators.

---

## 📊 Dataset & Pipeline Preprocessing
* **Data Source**: Telco Customer Churn (`WA_Fn-UseC_-Telco-Customer-Churn.csv`)
* **Cleaning & Type Correction**: Cleaned whitespace occurrences in `TotalCharges` and enforced numeric type casting with median imputation for newly onboarded customers (`tenure = 0`).
* **Preprocessing Pipeline**:
  * **Numerical Pipeline**: Robust median imputation coupled with standard feature scaling (`StandardScaler`).
  * **Categorical Pipeline**: Most frequent value imputation coupled with One-Hot Encoding (`OneHotEncoder(handle_unknown='ignore')`).
  * **Serialization**: Pipelines exported to disk and persisted on Amazon S3 (`preprocessor.pkl`).

---

## 🤖 Model Performance & Tuning Benchmarks
Multiple classification algorithms were trained and cross-validated. Because failing to identify an at-risk customer is significantly more expensive than offering an unnecessary retention perk, models were tuned targeting **Recall** and **ROC-AUC**.

| Model Candidate | Accuracy | Precision | Recall (Churn Capture) | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest Classifier | 79.21% | 64.21% | 48.93% | 55.54% | 0.8275 |
| **Logistic Regression (Baseline)** | 80.62% | 65.93% | 55.88% | 60.49% | 0.8422 |
| **Logistic Regression (Tuned - Final)** | **80.62%** | **65.93%** | **55.88%** | **60.49%** | **0.8422** |

* Hyperparameter optimization was conducted via 5-fold cross-validated `GridSearchCV` (`C=1.0`, `penalty='l2'`, `solver='lbfgs'`).
* **Result**: The final model catches **55.9% of churners** on the held-out test set (209 of 374), with 80.6% accuracy. Tuning selected the default `C=1.0`, so the tuned and baseline results are the same.

---

## 🏗️ System Architecture & Deployment

```text
├── .gitignore
├── Dockerfile                  # Container definition for cloud build
├── deploy.zip                  # Elastic Beanstalk cloud deployment package
├── requirements.txt            # Python dependencies
├── app/
│   └── app.py                  # Enterprise Streamlit UI & inference engine
├── data/
│   └── raw/                    # Raw source datasets
├── images/                     # Documentation UI screenshots
├── models/
│   ├── model.pkl               # Tuned classification estimator
│   └── preprocessor.pkl        # Scikit-learn ColumnTransformer
├── notebooks/
│   └── churn_analysis_and_modeling.ipynb # Granular end-to-end notebook
├── reports/
│   └── figures/                # EDA visualizations & correlation plots
└── src/
    ├── components/             # Ingestion, transformation & training modules
    └── pipelines/              # Training & prediction inference pipelines

---
AWS Cloud Storage Integration
The application uses an S3 fallback architecture:

When booting, the application checks local storage for models/model.pkl and models/preprocessor.pkl.

If absent, boto3 queries the S3 bucket telecom-churn-models-adeboye in eu-north-1 using instance metadata permissions granted through aws-elasticbeanstalk-ec2-role-churn.

Artifacts download to the runtime directory before inference endpoints initialize.

🚀 Running Locally
Clone the repository:

Bash


git clone [https://github.com/MayowaDATA/Telecom-churn-pre.git](https://github.com/MayowaDATA/Telecom-churn-pre.git)
cd Telecom-churn-pre
Create and activate a virtual environment:

Bash


python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate
Install dependencies:

Bash


pip install -r requirements.txt
Launch the application:

Bash


streamlit run app/app.py
Open your browser at http://localhost:8501.

👏 Acknowledgments & Professional Mentorship
Special professional appreciation and gratitude to Ogidi Chimuamanda (ogidichimuamanda@gmail.com) for her mentorship, technical guidance, and structured instructional approach throughout this capstone project.

👨‍💻 Author & Contact
Mayowa Ayodele Adeboye

GitHub: @MayowaDATA

LinkedIn: linkedin.com/in/mayowaadeboye

Portfolio: adeboyemayowa86.wixsite.com/data-analytics