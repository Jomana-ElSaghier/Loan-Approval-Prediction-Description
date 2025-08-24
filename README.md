# Loan-Approval-Prediction-Description

This project predicts whether a loan application will be approved using machine learning models. 
The focus is on **precision, recall, and F1-score** to ensure reliable predictions on imbalanced data.

---

## Project Overview
- **Goal:** Predict loan approval outcomes using classification models.  
- **Dataset:** Loan Approval Prediction dataset from Kaggle.  
- **Challenge:** Data contains missing values, categorical variables, and class imbalance.  
- **Approach:**  
  - Data preprocessing (handling missing values, encoding categorical features).  
  - Model training with **Logistic Regression** and **Decision Tree Classifier**.  
  - Addressed imbalance using **SMOTE (Synthetic Minority Oversampling Technique)**.  
  - Evaluated performance using **precision, recall, and F1-score** rather than accuracy.

---

## Tech Stack
- **Environment:** Google Colab  
- **Libraries:** Pandas, Scikit-learn, Imbalanced-learn (SMOTE)  

---

## Project Workflow
1. **Data Cleaning**  
   - Removed unwanted spaces in column names.  
   - Filled missing values appropriately (mode for categorical, median for numeric).  

2. **Feature Encoding**  
   - Converted categorical features using `LabelEncoder`.  

3. **Model Training**  
   - Logistic Regression  
   - Decision Tree Classifier  

4. **Handling Class Imbalance**  
   - Applied SMOTE to oversample the minority class.  

5. **Model Evaluation**  
   - Focused on **precision, recall, and F1-score**.  
   - Compared performance **before and after SMOTE**.  

---

## Results
- **Without SMOTE:** Higher precision but poor recall → model misses many approved loans.  
- **With SMOTE:** Balanced precision and recall → better F1-score and fairer predictions.  

---

## How to Run in Colab
1. Open the notebook directly in Google Colab:  
   [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](YOUR_NOTEBOOK_LINK_HERE)  

2. Upload the dataset 

3. Run all cells in order — Colab will install required libraries automatically:  
   ```python
   !pip install imbalanced-learn

