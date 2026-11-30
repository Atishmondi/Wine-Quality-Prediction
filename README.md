# Wine Quality Prediction

Predicting red wine quality (score 3–8) from 11 physicochemical properties with tree-based classifiers.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Atishmondi/Wine-Quality-Prediction/blob/main/wine_quality_prediction.ipynb)

## Dataset

UCI Red Wine Quality: 1,599 wines, 11 numeric features (acidity, sugar, sulphates, alcohol, …) and a `quality` label. No missing values. The classes are heavily imbalanced: most wines score 5 or 6, and only 10 score 3.

## Approach

- Explored feature correlations and distributions (heatmap, box plots, pair plot)
- Balanced the classes with SMOTE oversampling
- 80/20 train–test split and standard scaling
- Trained and compared a Decision Tree and a Random Forest (120 trees)

![Feature correlation heatmap](docs/correlation-heatmap.png)

## Results

| Model | Test accuracy | Weighted F1 |
|---|---|---|
| Decision Tree (entropy) | 76% | – |
| **Random Forest (120 trees)** | **86.4%** | **0.858** |

5-fold cross-validation of the Random Forest: **80.7%** mean accuracy.

**Limitation:** SMOTE was applied before the train–test split, so synthetic samples can leak into the test set and the scores above are likely optimistic. Resampling only the training fold would give a fairer estimate.

## Run it

Open the notebook in Colab with the badge above. Upload `winequality-red.csv` and update the path in the loading cell. To run it locally:

```bash
pip install pandas numpy scikit-learn imbalanced-learn xgboost seaborn matplotlib
jupyter notebook wine_quality_prediction.ipynb
```

Full write-up: [wine-quality-prediction-report.pdf](wine-quality-prediction-report.pdf)
