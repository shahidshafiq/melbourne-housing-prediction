%%writefile README.md
# Melbourne Housing Price Prediction

Masters Data Science project predicting property prices in Melbourne, Australia.

## Dataset
- Melbourne Housing Market dataset (~34,000 properties)
- Target: Price (AUD)
- Features: rooms, location, property type, distance to CBD, etc.

## Approach
1. **Cleaned** data: removed missing prices, clipped 1%/99% outliers
2. **Engineered** features: extracted YearSold and MonthSold from date
3. **Prevented leakage**: split before imputation, used train stats only
4. **Imputed** missing values: group medians (Type/Suburb) with global fallback
5. **Scaled** numerics, **one-hot encoded** Type
6. **Trained** Ridge, Random Forest, XGBoost
7. **Tuned** hyperparameters with RandomizedSearchCV
8. **Evaluated** with RMSE, R², and diagnostic plots

## Results
| Model | Test RMSE | Test R² |
|-------|-----------|---------|
| Ridge | $361,086 | 0.5610 |
| Random Forest | $246,098 | 0.7961 |
| XGBoost (default) | $240,759 | 0.8048 |
| **XGBoost (tuned)** | **~$235,000** | **~0.81** |

## Key Insight
Tree-based models significantly outperformed linear regression due to non-linear 
relationships in housing data. XGBoost achieved the best performance with an R² of 
~0.80 even before tuning. Hyperparameter tuning further improved results. Residual 
analysis revealed heteroscedasticity — errors increase with price, particularly for 
luxury properties above $2M.

## Requirements
- pandas, numpy, matplotlib
- scikit-learn, xgboost

## Run
```bash
jupyter notebook melbourne_housing.ipynb