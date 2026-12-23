# Explaining credit risk models

Can you see why a model turned someone down? This project compares models that are readable by design with tools that
explain a "black box" model, using [InterpretML](https://interpret.ml/) on a public loan dataset.

The explanations also exposed a data leak: one input was giving away the answer.

![ROC AUC with the leak, without it, and without gender](auc_with_and_without_leak.png)

## What it found

The first version of the notebook used `past_due_days` to predict whether a loan went to collection. That column is only
filled in after a borrower misses a payment, so it separates the two groups perfectly and would never be known when the
loan is approved.

| Model | With the leak | Leak removed | Leak and gender removed |
|---|---:|---:|---:|
| Logistic regression | 0.96 | 0.54 | 0.53 |
| Explainable Boosting Machine | 1.00 | 0.52 | 0.50 |
| Random forest | 1.00 | 0.52 | 0.51 |

Mean ROC AUC over 25 cross-validation scores. 1.0 is perfect and 0.5 is a coin flip.

- Without the leak, the remaining columns carry almost no information about who will repay.
- The Explainable Boosting Machine, Morris sensitivity, SHAP and LIME all ranked the leaking column first.
- Explaining a model does not make it useful: this dataset cannot support a lending decision.

## Files

| File | What it is |
|---|---|
| `ExplainableAI_v4.ipynb` | Current notebook, with the leak found and removed |
| `ExplainableAI_v3.ipynb`, `ExplainableAI_v3.html` | Original version, kept for comparison. **Its performance charts include the leak.** |
| `InterpretML docs*.pdf` | Step-by-step InterpretML notes, based on the original version |
| `Loan payments data.csv` | 500 loans, from [Kaggle](https://www.kaggle.com/zhijinzhai/loandata) |

## Run it

```bash
pip install -r requirements.txt
jupyter notebook ExplainableAI_v4.ipynb
```
