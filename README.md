# Credit Risk Modeling – End-to-End Machine Learning Project

This project presents a complete, production-style machine learning workflow
for predicting credit card default risk using tabular customer data.

The emphasis is not only on model performance, but on **correct methodology**:
preventing data leakage, diagnosing bias–variance trade-offs, selecting models
based on evidence, and translating model outputs into business decisions.

---

## Problem Statement

Predict whether a customer will default on their credit card payment using
historical financial and demographic data. This is a binary classification
problem with asymmetric business costs, where failing to identify defaulters
is significantly more expensive than rejecting low-risk customers.

---

## Project Highlights

- Leakage-proof preprocessing using scikit-learn Pipelines
- Systematic bias–variance diagnostics across model families
- Tree-based modeling for tabular business data
- Gradient Boosting for bias reduction after ensemble diagnostics
- Controlled hyperparameter tuning without contaminating test data
- Threshold tuning to align predictions with business risk preferences
- Interpretable feature importance analysis (non-causal)

---

## Modeling Approach

1. **Baselines**
   - Logistic Regression
   - Linear models to establish bias limitations

2. **Tree Models**
   - Decision Trees (depth-constrained for variance control)
   - Random Forests (variance reduction diagnostics)

3. **Ensemble Learning**
   - Gradient Boosting to reduce residual bias
   - Capacity-controlled weak learners

4. **Evaluation Strategy**
   - Train / validation / test split
   - One-time test evaluation before tuning
   - Final test evaluation after light tuning

5. **Decision Threshold Tuning**
   - Precision–recall trade-offs
   - Business-aligned risk management

---

## Results Summary

The final Gradient Boosting model demonstrates stable generalization
performance on unseen data. Threshold tuning allows flexible control
over default detection rates, enabling alignment with real-world
credit risk policies.

---

## Repository Structure

- `notebooks/` – Jupyter notebook with full analysis
- `reports/` – Rendered HTML version for easy viewing
- `data/` – Dataset placeholders (raw and processed)
- `requirements.txt` – Python dependencies

---

## Disclaimer

This project demonstrates predictive modeling techniques only.
Feature importance reflects model behavior and should not be
interpreted as causal inference.

---

## Author

**Archit Sharma**  
Aspiring Machine Learning Engineer / Data Scientist
