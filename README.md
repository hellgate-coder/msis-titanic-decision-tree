# Titanic Survival Prediction with a Decision Tree

A depth-2 decision tree that predicts passenger survival on the Titanic from sex and ticket class, with exploratory analysis, tree interpretation, feature importance, and evaluation.

**Course:** BIS 581, Central Michigan University (M.S. Information Systems)
**Term:** December 2026
**Tools:** Python, pandas, scikit-learn, matplotlib, Jupyter

## Problem

Which passenger characteristics best explain who survived the Titanic, and how well can a simple model predict survival from them?

## Dataset

`titanic-dataset.csv`: 891 passengers with 12 columns, including `Survived`, `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Cabin`, and `Embarked`. The model uses only `Sex` (coded as `SexCode`: male = 0, female = 1) and `Pclass`.

## Method

1. Load the data and inspect its shape and summary statistics.
2. Explore survival counts overall, by class, and by sex with frequency tables and crosstabs.
3. Encode `Sex` as `SexCode` and fit a decision tree with `max_depth=2` on `SexCode` and `Pclass`.
4. Interpret the tree and each node's Gini impurity.
5. Compute feature importance.
6. Evaluate on a held-out test set (179 rows) with a confusion matrix and accuracy.

## Results

| Measure | Value |
|---|---|
| Survived / did not survive | 342 / 549 |
| Female survival rate | 233 of 314 (74%) |
| Male survival rate | 109 of 577 (19%) |
| 1st class survival | 136 of 216 (63%) |
| 3rd class survival | 119 of 491 (24%) |
| Test accuracy | **77.65%** (139 of 179) |

**Confusion matrix (rows = actual, columns = predicted):**

|  | Predicted: did not survive | Predicted: survived |
|---|---|---|
| **Actual: did not survive** | 108 (true negatives) | 2 (false positives) |
| **Actual: survived** | 38 (false negatives) | 31 (true positives) |

**Feature importance:** `SexCode` 0.754, `Pclass` 0.246.

## Interpretation

- **Sex is the strongest predictor.** The tree first splits on sex. Among female passengers, the model predicts survival for most classes (the tree predicts survival for 2nd and 1st class women and not for 3rd class women). Among male passengers, it predicts non-survival.
- **Class refines the prediction.** Within each sex group, `Pclass` changes the prediction only for one branch, so it adds less than sex does.
- **The model is cautious.** Of the 33 passengers it predicted to survive, 31 did (precision about 94%). But it found only 31 of the 69 actual survivors in the test set (recall about 45%), so it misses many survivors. Adding features or a deeper tree might improve recall; this was not tested here.

## Files

- `titanic-decision-tree.ipynb`: the notebook with code and outputs
- `titanic-decision-tree.html`: the notebook exported to HTML
- `titanic-decision-tree.pdf`: the notebook exported to PDF
- `titanic-dataset.csv`: the dataset

## Running it

```bash
pip install pandas numpy scikit-learn matplotlib jupyter
jupyter notebook "titanic-decision-tree.ipynb"
```

The notebook reads `titanic-dataset.csv` from the same folder.
