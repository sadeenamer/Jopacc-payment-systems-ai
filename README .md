# 🇯🇴 JoPACC Payment Systems AI Platform

An end-to-end applied AI project that analyzes **Jordan's national payment systems** (CliQ, JoMoPay, eFAWATEERcom, ACH and ECCU) using monthly JoPACC data from **November 2022 to June 2026**.

The project combines **machine learning, explainable AI, anomaly detection, reinforcement learning, fuzzy logic, fairness analysis and an LLM**. Everything runs inside one **Flask web app** called the *JoPACC Mission Control Portal*.

---

## ✨ Features

| Module | What it does |
|--------|--------------|
| 🔍 **Anomaly Detection** | Checks user input with **Isolation Forest** before any prediction and blocks unusual records |
| 📈 **Regression** | Predicts the total **transaction value (JOD)** |
| 🏷️ **Classification** | Classifies the activity level as **Low, Normal or High** |
| 🧠 **Explainable AI** | Explains every prediction with **SHAP** and **LIME** |
| 🤖 **LLM Explanations** | Uses the **Groq API** to turn SHAP and LIME results into plain-language explanations |
| ⚖️ **Fairness** | Checks for bias (e.g. by female participation level and by payment system) and compares the original models with fair ones |
| 🌫️ **Fuzzy Logic** | Scores system **growth (0–100)** from transactions, users and cash-out activity |
| 🎮 **Reinforcement Learning** | A **Q-learning** agent recommends the best sequence of actions for each payment system within a budget |

---

## 📂 Dataset

- **File:** `jopacc_system_month_november_2022_to_june_2026.csv`
- **214 monthly records** across 5 payment systems
- **50 columns**: users, transactions, values in JOD, demographics (nationality, gender, age), transaction types, billers, ACH currencies, returned cheques and an activity level

---

## 📊 Results

### Regression (transaction value)
| Model | R² | MAE (JOD) |
|-------|----|-----------|
| Linear Regression | 0.972 | 96.9 M |
| **Random Forest** ✅ | **0.981** | **83.0 M** |

### Classification (activity level)
| Model | Accuracy | F1 Score |
|-------|----------|----------|
| Logistic Regression | 65.1% | 0.62 |
| **Random Forest** ✅ | **79.1%** | **0.79** |

### Anomaly Detection
Isolation Forest and One-Class SVM were compared using synthetic anomalies. The app uses **Isolation Forest**.

### Fairness
- Metrics: **Disparate Impact Ratio (DIR)**, **Demographic Parity**, **Equalized Odds**, **Mean Prediction Difference** and **error parity**
- Mitigation methods tried: **pre-processing (reweighing)**, **in-processing (sample weights)** and **post-processing (threshold tuning)**
- The app shows the original prediction and the **fair-model prediction** side by side

### Reinforcement Learning
- Q-learning with budget-limited actions and a different action set for each system (e.g. *"Reduce Cash-Out Dependency"* for JoMoPay)
- Two hyperparameter configurations were compared, and the best policy is saved in `rl_policy.pkl`

---

## 🗂️ Project Structure

```
├── app.py                         # Flask web app (main entry point)
├── model.py                       # Loads models, predictions, SHAP, anomaly check
├── lime_explainer.py              # LIME explanations
├── groq_api.py                    # LLM explanations via Groq
├── fuzzy_logic.py                 # Fuzzy growth evaluator
├── rl_logic.py                    # RL action recommendations
├── BiasFairness.py                # Fairness metrics classes
├── rl_policy.pkl                  # Trained Q-learning policy
├── models/                        # Saved ML models, scalers, encoders, explainers
├── templates/                     # HTML pages for the web app
├── jopacc_system_month_...csv     # Dataset
│
├── preprocessing and regression and classification models.ipynb
├── activity2_anomaly_detection.ipynb
├── activity3_rl.ipynb
├── activity4_fuzzy_logic.ipynb
├── activity5_fairness.ipynb
├── shap.ipynb
└── Groq_LLM.ipynb
```

---

## 🚀 How to Run

1. **Clone the repo**
   ```bash
   git clone https://github.com/sadeenamer/jopacc-payment-systems-ai.git
   cd jopacc-payment-systems-ai
   ```

2. **Install the requirements**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set your Groq API key** (free at [console.groq.com](https://console.groq.com))
   ```bash
   # Windows
   set GROQ_API_KEY=your_key_here
   # Mac / Linux
   export GROQ_API_KEY=your_key_here
   ```

4. **Run the app**
   ```bash
   python app.py
   ```
   Then open **http://127.0.0.1:5000** in your browser.

---

## 🛠️ Tech Stack

Python · Flask · scikit-learn · SHAP · LIME · scikit-fuzzy · NumPy · Pandas · Matplotlib · Groq LLM API · HTML/CSS

---

## 👤 Author

**Sadeen Abusoud**: Applied AI Final Project
