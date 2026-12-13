# Customer Churn Prediction 📉

Predicting which customers are likely to leave, so a business can step in and save them before it's too late. 

## The Short Version
Losing a customer is way more expensive than keeping one. I built a machine learning model to flag at-risk customers. Instead of just throwing complex algorithms at the data, I focused on **feature engineering**. By creating a simple new metric—*customer service calls per app session*—I boosted the model's ability to catch churners (Recall) from **59% to 76%**.

## What I Did
1. **Cleaned messy real-world data**: Handled weird separators, European-style decimals (e.g., `244,7`), and encoding issues.
2. **Built a baseline**: Started with a Random Forest model, using `class_weight='balanced'` to handle the fact that most customers *don't* churn.
3. **Engineered features**: Noticed the model was confused by heavy app users who also called support. Created a ratio feature (`calls_per_app_session`) which became a top predictor.
4. **Tuned for business value**: Adjusted the prediction threshold. Catching a churner is more valuable than the cost of a small retention discount, so I optimized for Recall over pure Accuracy.
5. **Saved the model**: Exported the final model using `joblib` so it's ready to be plugged into an app or API.

## Tech Stack
- **Python**, **Pandas**, **NumPy**
- **Scikit-Learn** (Random Forest, GridSearchCV)
- **Matplotlib** & **Seaborn** (for visualizing feature importance)
- **Joblib** (model saving)

## How to Run
1. Clone this repo.
2. Install dependencies: `pip install pandas numpy matplotlib seaborn scikit-Status`
3. Open `cleaning.ipynb` in Jupyter or VS Code and run the cells top to bottom.

---
*Built as a hands-on project to practice the full ML workflow: from messy data to a business-ready model.*