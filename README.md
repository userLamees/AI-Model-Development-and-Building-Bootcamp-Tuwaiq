# Supervised Learning — Customer Spending

Two supervised learning projects on the same e-commerce customer data, comparing all the supervised algorithms covered in the Tuwaiq AI Model Development and Building Bootcamp.

| Project | Question | Algorithms | Selection metric |
|---|---|---|---|
| **Regression** | How much will each customer spend next month? | Linear Regression, KNN, Decision Tree, Random Forest, Gradient Boosting, SVR | MAE |
| **Classification** | Will the customer be a high spender (≥ 250 SAR) next month? | Logistic Regression, KNN, Decision Tree, Random Forest, Gradient Boosting, SVC, Naive Bayes | ROC-AUC |

---

## Problem Statement

An e-commerce company wants to predict customer spending for **October 2026**. The prediction is made at the end of **2026-09-30**, so only information available on that date is used as input. October data is used only to build the target.

| Window | Dates | Used for |
|---|---|---|
| Historical | 2026-06-01 → 2026-09-30 | Features |
| Target | 2026-10-01 → 2026-10-31 | Target |

## Dataset

| File | Rows | Description |
|---|---|---|
| `customer_profiles_challenge.csv` | 420 | One row per customer: city, loyalty tier, age, household size, income, preferred channel, app sessions, support tickets |
| `customer_transactions_challenge.csv` | 4,887 | One row per order: date, channel, category, quantity, subtotal, discount, shipping, refund, status, payment method, promo code |

The tables have a one-to-many relationship (one customer → many transactions), joined on `customer_id`.

**Targets**

- **Regression:** `october_net_spend` is the customer's total net spend in October. Customers with no October orders get 0. Mean 368 SAR, median 238 SAR, max 5,074 SAR. The target is right-skewed (skew = 3.9), and 50 customers (12%) spent 0.
- **Classification:** `high_spender_next_month` = 1 if `october_net_spend ≥ 250 SAR`, else 0. There are 217 customers in class 0 (51.7%) and 203 in class 1 (48.3%). The classes are almost balanced, so no resampling is needed.

## EDA & Data Quality

16 data quality issues were documented before cleaning, including:

- **Impossible values:** ages of −3, 0, 122 and 145, and a household size of 0. These were set to NaN and imputed later.
- **Inconsistent labels:** 18 city labels for about 7 cities and 15 loyalty labels for 4 tiers. Fixed with `strip()` and `lower()`.
- **Mixed date formats:** `YYYY-MM-DD`, `DD/MM/YYYY` and `YYYY/MM/DD`. Each format was parsed explicitly.
- **Duplicates:** 17 exact duplicate transactions and 9 duplicate IDs. Dropped.
- **Missing order dates:** 20 transactions. Dropped, because they cannot be assigned to either the history or the target window.
- **Bad subtotals:** negative values, and extreme values of 22,000 and 15,000 SAR. Treated as data-entry errors.

## Data Preprocessing

- **Net order spend** = subtotal − discount + shipping − refund. Cancelled orders count as 0, and negative results are clipped to 0.
- **Encoding:** `marketing_opt_in` → 0/1. `city`, `loyalty_tier` and `preferred_channel` → one-hot.
- **Missing values:** filled with the median, plus missing flags (`income_missing`, `tenure_missing`). Missing `preferred_channel` → `"unknown"`.
- **Train/test split:** 80/20 with `random_state=42`. The classification split also uses `stratify=y`.
- **No leakage:** imputation and scaling are fitted inside a scikit-learn `Pipeline`, so each CV fold uses only its own training data. `october_net_spend` is removed from X in the classification project.

## Feature Engineering

The transactions were aggregated into **one row per customer**, giving 41 features in total.

| Category | Features |
|---|---|
| RFM | `recency_days`, `frequency`, `monetary_total` |
| Order behavior | `avg_order_value`, `max_order_value`, `order_value_std`, `avg_quantity` |
| Discounts / promotions | `avg_discount`, `promo_usage_rate`, `discount_rate` |
| Returns / cancellations | `return_rate`, `cancellation_rate`, `refund_rate` |
| Preferences | `category_diversity`, `app_order_share`, `store_order_share`, `payment_diversity` |
| Time-based | `spend_last_30d`, `spend_prev_30d`, `spend_trend`, `active_months` |
| Profile | `customer_tenure_days`, encoded city / loyalty tier / channel |

A leakage audit checked every feature against the cutoff date.

## Model Implementation

**Evaluation protocol (same for both projects)**

- **Tuning:** hyperparameters are tuned with `GridSearchCV` using 5-fold cross-validation on the training data only. Regression uses `KFold`, classification uses `StratifiedKFold`.
- **Scaling:** applied inside the pipeline for distance-based models (KNN, SVR/SVC) and for Logistic Regression.
- **Overfitting check:** the training score is compared with the CV score.
- **Test set:** used **once**, at the end, to evaluate all models.

**Regression models**

| Model | Tuned hyperparameters |
|---|---|
| Linear Regression (baseline) | — |
| KNN | `n_neighbors`, `weights`, `p` |
| Decision Tree | `max_depth`, `min_samples_split`, `min_samples_leaf` |
| Random Forest | `max_depth`, `min_samples_leaf`, `max_features` |
| Gradient Boosting | `learning_rate`, `n_estimators`, `max_depth`, `min_samples_leaf`, `subsample`, `loss` |
| SVR | `C`, `epsilon`, `gamma` |

Metrics: **MAE, RMSE, R²**

**Classification models**

| Model | Tuned hyperparameters |
|---|---|
| Logistic Regression (baseline) | — |
| KNN | `n_neighbors`, `weights`, `p` |
| Decision Tree | `criterion`, `max_depth`, `min_samples_leaf`, `min_samples_split` |
| Random Forest | `max_depth`, `min_samples_leaf`, `max_features` |
| Gradient Boosting | `learning_rate`, `n_estimators`, `max_depth`, `min_samples_leaf`, `subsample` |
| SVC | `kernel`, `C`, `gamma` |
| Naive Bayes (Gaussian) | `var_smoothing` |

Metrics: **Accuracy, Precision, Recall, F1-Score, Confusion Matrix, ROC-AUC.** A threshold analysis also compares 0.50 with 0.40.

## Model Comparison

### Regression

| Model | CV MAE | CV R² | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|---|
| **Gradient Boosting** | **250.65** | **0.231** | 197.91 | **259.51** | **0.400** |
| Random Forest | 255.12 | 0.212 | 207.24 | 270.80 | 0.347 |
| SVR | 255.89 | 0.097 | 196.40 | 277.95 | 0.312 |
| Decision Tree | 256.98 | 0.168 | 210.51 | 284.36 | 0.280 |
| KNN | 262.49 | 0.159 | 212.79 | 282.88 | 0.287 |
| Linear Regression | 295.87 | 0.123 | **191.97** | 266.75 | 0.366 |

Overfitting (Train R² − CV R²): Linear 0.402, KNN 0.064, Decision Tree 0.288, Random Forest 0.366, Gradient Boosting 0.216, SVR 0.091.

### Classification

| Model | CV ROC-AUC | CV F1 | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|---|
| **Gradient Boosting** | **0.760** | 0.636 | 0.679 | 0.667 | 0.683 | 0.675 | 0.756 |
| Random Forest | 0.757 | **0.659** | 0.690 | 0.683 | 0.683 | 0.683 | 0.771 |
| Naive Bayes | 0.750 | 0.524 | 0.714 | **0.840** | 0.512 | 0.636 | **0.776** |
| SVC (linear) | 0.746 | 0.625 | **0.726** | 0.725 | 0.707 | 0.716 | 0.775 |
| KNN | 0.735 | 0.614 | 0.679 | 0.675 | 0.659 | 0.667 | 0.767 |
| Logistic Regression | 0.724 | 0.615 | **0.726** | 0.714 | **0.732** | **0.723** | 0.772 |
| Decision Tree | 0.711 | 0.650 | 0.667 | 0.659 | 0.659 | 0.659 | 0.691 |

Overfitting (Train ROC-AUC − CV ROC-AUC): Logistic 0.096, KNN 0.008, Decision Tree 0.093, Random Forest 0.179, Gradient Boosting 0.078, SVC 0.056, Naive Bayes 0.008.

## Best Model

- **Regression: Gradient Boosting (tuned)** with `learning_rate=0.01`, `loss="huber"`, `max_depth=2`, `min_samples_leaf=5`, `n_estimators=300` and `subsample=0.8`. It had the lowest validation MAE and the most stable results across folds. It captures non-linear relationships, and the Huber loss limits the effect of extreme spenders.
- **Classification: Gradient Boosting (tuned)** with `learning_rate=0.05`, `max_depth=1`, `min_samples_leaf=20`, `n_estimators=100` and `subsample=0.8`. It had the highest validation ROC-AUC. Its 100 one-split trees learn a threshold effect for each feature while staying strongly regularized (train–CV gap 0.078).

## Evaluation Results

**Regression:** Gradient Boosting reached a validation MAE of 250.7 SAR (R² 0.231). On the test set it scored MAE 197.9 SAR, RMSE 259.5 SAR and R² 0.400, the best test R² and RMSE. Linear Regression had a slightly lower test MAE (192.0), but the difference is small on 84 test customers.

**Classification:** Gradient Boosting reached a validation ROC-AUC of 0.760. On the test set it scored Accuracy 0.679, Precision 0.667, Recall 0.683, F1 0.675 and ROC-AUC 0.756 (TN 29, FP 14, FN 13, TP 28). On the test set, Naive Bayes, SVC and Logistic Regression scored slightly higher ROC-AUC (0.772–0.776), but all models except the Decision Tree are within about 0.02, which is within the CV variation on 84 test customers.

## Conclusion

- **Regression:** Every tuned model beat the Linear Regression baseline in validation. Tuning mattered most for the unlimited Decision Tree and for Gradient Boosting, which both overfit with default settings. Past spending (`monetary_total`, `spend_last_30d`) and app activity (`app_sessions_30d`) were the strongest signals in every model. The main limitation is that one month of spending is noisy: the best model explains about 23–40% of the variation and underpredicts high spenders. Next steps would be a log-transformed target, a two-stage model and richer time-based features.
- **Classification:** Gradient Boosting reached a validation ROC-AUC of 0.760. On the test set it scored Accuracy 0.679, Precision 0.667, Recall 0.683, F1 0.675 and ROC-AUC 0.756 (TN 29, FP 14, FN 13, TP 28). On the test set, Naive Bayes, SVC and Logistic Regression scored slightly higher ROC-AUC (0.772–0.776), but all models except the Decision Tree are within about 0.02, which is within the CV variation on 84 test customers.

## Project Structure

```
├── data/
│   ├── customer_profiles_challenge.csv
│   └── customer_transactions_challenge.csv
├── regression/
│   └── Customer_Spending_Regression_Models.ipynb
├── classification/
│   └── Customer_Spending_Classification_Models.ipynb
├── requirements.txt
└── README.md
```

## How to Run

```bash
pip install pandas numpy matplotlib scikit-learn jupyter
jupyter notebook
```

On Google Colab, upload a notebook together with both CSV files, then run all cells.
