# 🏠 Bangalore House Price Prediction

> Predict residential property prices in Bangalore using **Linear Regression** with extensive data cleaning, outlier removal, and **GridSearchCV** model selection — with the trained model exported as a deployable pickle file.

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat-square&logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?style=flat-square&logo=scikit-learn)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=flat-square&logo=pandas)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

</div>

---

## 📌 Overview

This project builds a house price prediction model for Bangalore real estate using the `Banglore_house_data.csv` dataset. It involves heavy data cleaning, feature engineering, two rounds of outlier removal, one-hot encoding of 242+ locations, and GridSearchCV-based model comparison across three algorithms — with the best model saved as a pickle for deployment.

---

## 🗂️ Project Structure

```
House-Price-Prediction/
├── HOUSE_PRICE_PRED.ipynb              # Main notebook
├── Banglore_house_data.csv             # Raw dataset
├── banglore_house_rates_model.pickle   # Trained model (exported)
├── columns.json                        # Feature column names (for deployment)
├── LICENSE
└── README.md
```

---

## 🚀 Features

- ✅ **10-step data cleaning pipeline** — nulls, range sqft, BHK extraction, rare location grouping
- ✅ **Two rounds of outlier removal** — by price-per-sqft and BHK cross-comparison
- ✅ **GridSearchCV** model selection across Linear Regression, Lasso & Decision Tree
- ✅ **242+ locations** one-hot encoded into model features
- ✅ `predict_price()` function for any location/sqft/bath/BHK combination
- ✅ Model exported as **pickle** + `columns.json` for easy deployment

---

## 📊 Sample Predictions

| Location | Sqft | Bath | BHK | Predicted Price |
|---|---|---|---|---|
| 1st Phase JP Nagar | 1000 | 2 | 2 | ~₹83.7 Lakhs |
| 1st Phase JP Nagar | 1000 | 3 | 3 | ~₹88.0 Lakhs |
| Indira Nagar | 1000 | 2 | 2 | ~₹186.0 Lakhs |
| Indira Nagar | 2200 | 3 | 3 | ~₹444.0 Lakhs |

---

## 🧹 Data Cleaning Pipeline

### Step 1 — Drop irrelevant columns
```python
df1 = data.drop(['area_type', 'society', 'availability', 'balcony'], axis='columns')
```

### Step 2 — Handle missing values
```python
df2 = df1.dropna()
```

### Step 3 — Extract BHK from size column
```python
df2['bhk'] = df2['size'].apply(lambda x: int(x.split(' ')[0]))
```

### Step 4 — Convert sqft ranges to numbers
```python
def convert_sqft_to_num(x):
    tokens = x.split('-')
    if len(tokens) == 2:
        return (float(tokens[0]) + float(tokens[1])) / 2
    try:
        return float(x)
    except:
        return None

df3['total_sqft'] = df3['total_sqft'].apply(convert_sqft_to_num)
```

### Step 5 — Engineer price-per-sqft feature
```python
df4['price_per_sqft'] = df4['price'] * 100000 / df4['total_sqft']
```

### Step 6 — Group rare locations
```python
location_stats_less_than_10 = location_stats[location_stats <= 10]
df4.location = df4.location.apply(
    lambda x: 'other' if x in location_stats_less_than_10 else x)
```

### Step 7 — Remove low sqft-per-BHK listings
```python
df5 = df4[~(df4.total_sqft / df4.bhk < 300)]
```

### Step 8 — Remove price-per-sqft outliers (per location)
```python
def remove_pps_outliers(df):
    df_out = pd.DataFrame()
    for key, subdf in df.groupby('location'):
        m = np.mean(subdf.price_per_sqft)
        st = np.std(subdf.price_per_sqft)
        reduced_df = subdf[
            (subdf.price_per_sqft > (m - st)) &
            (subdf.price_per_sqft <= (m + st))]
        df_out = pd.concat([df_out, reduced_df], ignore_index=True)
    return df_out
```

### Step 9 — Remove BHK-based outliers
Remove 3 BHK listings whose price-per-sqft is lower than the mean for 2 BHK in the same location — an unrealistic pricing signal.

### Step 10 — Remove bathroom anomalies
```python
df8 = df7[df7.bath < df7.bhk + 2]
```

---

## 🧠 Model Selection — GridSearchCV

Three models are compared automatically across hyperparameter grids using 5-fold `ShuffleSplit` cross-validation:

| Model | Params Tuned | Result |
|---|---|---|
| **Linear Regression** ⭐ | `normalize: [True, False]` | **Best model** |
| Lasso | `alpha: [1, 2]`, `selection: ['random', 'cyclic']` | Compared |
| Decision Tree | `criterion`, `splitter` | Compared |

```python
def find_best_model_using_gridsearchcv(X, y):
    algos = {
        'linear_regression': {'model': LinearRegression(), 'params': {'normalize': [True, False]}},
        'lasso': {'model': Lasso(), 'params': {'alpha': [1, 2], 'selection': ['random', 'cyclic']}},
        'decision_tree': {'model': DecisionTreeRegressor(), 'params': {'criterion': ['mse','friedman_mse'], 'splitter': ['best','random']}}
    }
    scores = []
    cv = ShuffleSplit(n_splits=5, test_size=0.2, random_state=0)
    for algo_name, config in algos.items():
        gs = GridSearchCV(config['model'], config['params'], cv=cv, return_train_score=False)
        gs.fit(X, y)
        scores.append({'model': algo_name, 'best_score': gs.best_score_, 'best_params': gs.best_params_})
    return pd.DataFrame(scores, columns=['model', 'best_score', 'best_params'])
```

---

## 🔮 Predict Any House Price

```python
def predict_price(location, sqft, bath, bhk):
    loc_index = np.where(X.columns == location)[0][0]
    x = np.zeros(len(X.columns))
    x[0] = sqft
    x[1] = bath
    x[2] = bhk
    if loc_index >= 0:
        x[loc_index] = 1
    return lr_clf.predict([x])[0]

predict_price('Indira Nagar', 1000, 2, 2)   # → ~186 Lakhs
predict_price('Indira Nagar', 2200, 3, 3)   # → ~444 Lakhs
```

---

## 💾 Model Export

```python
# Save trained model
import pickle
with open('banglore_house_rates_model.pickle', 'wb') as f:
    pickle.dump(lr_clf, f)

# Save feature column names for deployment
import json
columns = {'data_columns': [col.lower() for col in X.columns]}
with open("columns.json", "w") as f:
    f.write(json.dumps(columns))
```

> The pickle file and `columns.json` are ready to plug into a **Flask** or **FastAPI** backend.

---

## 📈 Training Configuration

| Parameter | Value |
|---|---|
| Test split | 20% |
| Random state | 10 |
| CV strategy | ShuffleSplit (5 folds) |
| Best algorithm | Linear Regression |
| Locations encoded | 242+ (one-hot) |

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| 🐼 `Pandas` | Data loading & manipulation |
| 🔢 `NumPy` | Numerical operations |
| 🤖 `scikit-learn` | Models, GridSearchCV, cross-validation |
| 📊 `Matplotlib / Seaborn` | Scatter plots, histograms |
| 💾 `Pickle + JSON` | Model & column export for deployment |

---

## ⚙️ Installation

```bash
# 1. Clone the repository
git clone https://github.com/trisha2103/House-Price-Prediction.git
cd House-Price-Prediction

# 2. Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn

# 3. Launch the notebook
jupyter notebook HOUSE_PRICE_PRED.ipynb
```

> 💡 The dataset (`Banglore_house_data.csv`) and trained model (`banglore_house_rates_model.pickle`) are already included in the repo.

---

## 👩‍💻 Author

**Trisha** — [@trisha2103](https://github.com/trisha2103)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

<p align="center">Made with ❤️ using Python, scikit-learn & Pandas</p>
