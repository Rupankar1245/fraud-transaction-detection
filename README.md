# Fraud Transaction Detection

## Overview
This project focuses on identifying fraudulent financial transactions using machine learning.
The goal is to build a basic but effective fraud detection pipeline by analyzing transaction-level
data and classifying each transaction as either fraudulent or legitimate.

The project was implemented as part of an internship task and emphasizes understanding
real-world fraud patterns rather than achieving perfect accuracy.

---

## Dataset Description
The dataset consists of daily transaction records stored in `.pkl` files, where each file
represents transactions for a specific date (yyyy-mm-dd.pkl).

Each transaction contains the following key attributes:
- Transaction amount
- Customer identifier
- Terminal (merchant) identifier
- Fraud label (0 = legitimate, 1 = fraud)

Fraud labels are simulated based on transaction amount thresholds, compromised terminals,
and suspicious customer behavior.

---

## Approach and Methodology
1. Loaded all daily PKL files and merged them into a single dataset
2. Performed basic exploratory analysis to understand fraud distribution
3. Selected relevant numerical features for modeling
4. Split the dataset into training and testing sets
5. Trained a Logistic Regression model as a baseline classifier
6. Evaluated performance using accuracy and confusion matrix

The implementation focuses on clarity, modular code structure, and reproducibility.

---

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- VS Code

---

## Results
- Dataset Size: ~1.75 million transactions
- Model Accuracy: ~99.27%
- The confusion matrix shows that while most legitimate transactions are correctly classified,
  some fraudulent transactions are missed due to class imbalance.

This behavior reflects real-world fraud detection challenges, where fraud cases are rare
compared to genuine transactions.

