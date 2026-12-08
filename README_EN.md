# (GWO / PSO / WOA / MFO)

---

## 1. File List

| --- | --- | --- | --- |
| `GWO_SVM.py` | Grey Wolf Optimizer | C、gamma、epsilon |  α/β/δ  |
| `PSO_SVM.py` | Particle Swarm Optimization | C、gamma、epsilon | 0.9→0.4 |
| `WOA_SVM.py` | Whale Optimization Algorithm | C、gamma、epsilon |
| `MFO_SVM.py` | Moth-Flame Optimization | C、gamma、epsilon | N → 1 |
| `README.md` | 

---

## 2. Environmental dependence

```
Python >= 3.9
numpy >= 1.20
pandas >= 1.3
scikit-learn >= 1.0
matplotlib >= 3.4
joblib >= 1.1
```

Installation command：

```bash
pip install numpy pandas scikit-learn matplotlib joblib
```

Python 3.13 + numpy 2.5 + pandas 3.1 + scikit-learn 1.9 + matplotlib 3.11 (Windows 11)

---

## 3. Quick Start

```bash
# 1) 
python GWO_SVM.py
python PSO_SVM.py
python WOA_SVM.py
python MFO_SVM.py

# 2) (CSV）
python GWO_SVM.py --data data.csv
python PSO_SVM.py --data data.csv 

# 3) (CSV)
python WOA_SVM.py --task classification --data cls.csv

# 4) pre
python GWO_SVM.py --predict new_samples.csv --model results/GWO_SVM_model.joblib
```

---

## 4. Data format requirements

- `.csv`（UTF-8 or BOM for UTF-8)
- **y**， `--target`


---

## 5. Algorithm framework and hyperparameter search

| --- | --- | --- | --- |
| C | log10 C ∈ [-1, 2.5]， 0.1 ~ 316 | 10^pos |
| gamma（RBF） | log10 gamma ∈ [-3, 1]， 0.001 ~ 10 | 10^pos | 
| epsilon | log10 epsilon ∈ [-3, 0]， 0.001 ~ 1 | 10^pos | 



| --- | --- | --- |
| GWO | α、β、δ  | `X(t+1) = (X1+X2+X3)/3`，`Xi = X_leader - A·|C·X_leader - X|`，`a: 2→0` |
| PSO  `v = w·v + c1·r1·(pbest-x) + c2·r2·(gbest-x)`，`w: 0.9→0.4` |
| WOA  `|A|<1` `|A|≥1` `p≥0.5`  `X = D'·e^{bl}·cos(2πl) + X*` |
| MFO `M = D·e^{bt}·cos(2πt) + F`， `N→1`  |

---



## 6. command-line argument

| --- | --- | --- |
| `--data` | 
| `--target` | last |
| `--task` | `regression` | `regression`  |
| `--test-size` | `0.2` |  |
| `--pop` | `20` | 
| `--iter` | `1000` |
| `--cv` | `5` | 
| `--seed` | `42` | 
| `--n-samples` | `400` | 
| `--outdir` | `results` |
| `--predict` | 无 | 
| `--model` | 
| `--out-csv` |  `*_predicted.csv` |

---

## 7. output file

 `--outdir`（ `results/`）
e.g.
| --- | --- |
| `GWO_SVM_summary.json` | 
| `GWO_SVM_convergence.csv` | 
| `GWO_SVM_convergence.png` | 
| `GWO_SVM_prediction.png` | 
| `GWO_SVM_predictions.csv` |  `y_true` and `y_pred` |
| `GWO_SVM_model.joblib` | `model`、`x_scaler`、`y_scaler`、`params`、`feature_names`、`metrics` |

---

## 8. Model Reuse: Predicting New Samples

```bash
python GWO_SVM.py --predict new_samples.csv --model results/GWO_SVM_model.joblib
```

```python
import joblib
import pandas as pd

bundle = joblib.load("results/GWO_SVM_model.joblib")
cols = bundle["feature_names"]                     

df = pd.read_csv("new_samples.csv")
X = bundle["x_scaler"].transform(df[cols].to_numpy(float))
pred = bundle["model"].predict(X)
if bundle["task"] == "regression":
    pred = bundle["y_scaler"].inverse_transform(pred.reshape(-1, 1)).ravel()

df["prediction"] = pred
df.to_csv("predicted.csv", index=False, encoding="utf-8-sig")
```


***Note that, all required references have been cited in the article.***