# House Price Prediction with Multiple Linear Regression

**In brief:** on 545 house listings, a linear model selected by backward elimination (11 of 13 features) reaches a test R² of about 0.67 (adjusted R² 0.648) with a mean absolute error of about 832,000 price units. Area, bathrooms and stories carry the largest coefficients. The model under-predicts the most expensive houses, so it is best suited to mid-range estimates.

This project explores house prices with exploratory data analysis, compares three feature-selection approaches, evaluates linear regression models, and includes an interactive calculator in a Jupyter notebook.

The analysis and calculator are in [`main.ipynb`](./main.ipynb). The model uses the price values as they appear in the dataset; the dataset does not specify a currency, so this project does not assign one.

## Contents

- [Project overview](#project-overview)
- [Dataset](#dataset)
- [Workflow](#workflow)
- [Feature-selection methods](#feature-selection-methods)
- [Test-set results](#test-set-results)
- [Selected model and interpretation](#selected-model-and-interpretation)
- [Interactive calculator](#interactive-calculator)
- [Limitations](#limitations)
- [Run the notebook](#run-the-notebook)
- [Project files](#project-files)

## Project overview

The goal is to estimate a house's listed price from its size, layout, and amenities, while comparing ways to select a smaller set of useful predictors.

The notebook covers:

1. Data checks and exploratory plots.
2. Encoding categorical features and scaling numeric features.
3. A baseline OLS model and three feature-selection methods.
4. Comparison on a held-out test split.
5. Residual diagnostics, a model equation, and feature-impact analysis.
6. An `ipywidgets` calculator built around the selected model.

## Dataset

The project uses [`Housing.csv`](./Housing.csv), containing 545 houses, 12 input features, and the `price` target. The notebook reports no missing values.

| Feature type | Columns |
| --- | --- |
| Numeric | `area`, `bedrooms`, `bathrooms`, `stories`, `parking` |
| Yes/no | `mainroad`, `guestroom`, `basement`, `hotwaterheating`, `airconditioning`, `prefarea` |
| Categorical | `furnishingstatus` |
| Target | `price` |

The data is a publicly available housing-price dataset (commonly distributed on Kaggle); see [Acknowledgements](#acknowledgements). The CSV has no currency field. Prices, model coefficients, and calculator values are therefore shown as raw dataset price units, without a currency symbol.

## Workflow

- **Preprocessing:** yes/no columns are encoded as 0/1; `furnishingstatus` is one-hot encoded with a reference category.
- **Split:** 70% training and 30% test data, using `random_state=100`.
- **Scaling:** `MinMaxScaler` is fitted on the training data for the five numeric predictors, then applied to both splits.
- **Modeling:** OLS models are fitted with `statsmodels`, which provides coefficient tests and model diagnostics.
- **Evaluation:** test-set R², adjusted R², mean absolute error (MAE), and root mean squared error (RMSE).
- **Diagnostics:** variance inflation factors (VIF) and residual plots for the selected model.

## Feature-selection methods

| Method | Selection approach | Features retained |
| --- | --- | ---: |
| RFE (10) | Scikit-learn Recursive Feature Elimination with a fixed target of 10 features. | 10 |
| RFE + Backward (9) | Backward elimination applied to the RFE-selected features. | 9 |
| Backward (11) | Repeatedly drops the least significant feature (p-value threshold 0.05); checks VIF against 5 when p-values pass. | 11 |
| Forward (12) | Adds the feature that most improves training adjusted R², stopping when no addition improves it. | 12 |

The final model is selected from the feature-selected linear models using the highest test adjusted R²; the full model is excluded from that selection.

## Test-set results

All five linear models are evaluated on the same 164-house test split. Values below are from the notebook's saved comparison output; MAE and RMSE are in raw dataset price units.

| Model | Features | Test R² | Test adjusted R² | MAE | RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full (13) | 13 | 0.6730 | 0.6446 | 835,899 | 1,133,124 |
| RFE (10) | 10 | 0.6520 | 0.6292 | 873,925 | 1,168,907 |
| RFE + Backward (9) | 9 | 0.6482 | 0.6276 | 870,180 | 1,175,276 |
| **Backward (11) — selected** | **11** | **0.6714** | **0.6476** | **832,470** | **1,135,906** |
| Forward (12) | 12 | 0.6731 | 0.6471 | 835,331 | 1,132,876 |

**Backward (11)** is selected because it has the highest test adjusted R² among the feature-selected models and the lowest MAE. Forward (12) has a marginally higher R², but a slightly lower adjusted R².


> The test split is used both to compare models and to choose the final model. Treat these metrics as a comparison on this split, not as an unbiased final estimate of generalization performance.

## Selected model and interpretation

The selected **Backward (11)** model uses 11 features:

`area`, `bathrooms`, `stories`, `mainroad`, `guestroom`, `basement`, `hotwaterheating`, `airconditioning`, `parking`, `prefarea`, and `unfurnished`.

The equation below uses scaled values for numeric features and 0/1 values for indicator features. Its output remains in the dataset's price units.

```text
Price = 2,162,587
      + 2,711,322 × area
      + 2,269,343 × bathrooms
      + 1,360,025 × stories
      +   563,621 × mainroad
      +   347,621 × guestroom
      +   276,243 × basement
      +   997,956 × hotwaterheating
      +   768,453 × airconditioning
      +   726,166 × parking
      +   688,877 × prefarea
      -   373,261 × unfurnished
```

Because numeric features are scaled to 0–1, each numeric coefficient represents the model's estimated change from the feature's training minimum to maximum, holding other features fixed. Indicator coefficients compare the 1 category with its reference category. These are model associations, not proof of causal effects.

The notebook's relative feature-impact calculation ranks absolute coefficients as a share of their total:

| Feature | Relative impact | Direction |
| --- | ---: | --- |
| Area | 24.5% | Raises price |
| Bathrooms | 20.5% | Raises price |
| Stories | 12.3% | Raises price |
| Hot-water heating | 9.0% | Raises price |
| Air conditioning | 6.9% | Raises price |
| Parking | 6.6% | Raises price |
| Preferred area | 6.2% | Raises price |
| Main-road access | 5.1% | Raises price |
| Unfurnished | 3.4% | Lowers price |
| Guest room | 3.1% | Raises price |
| Basement | 2.5% | Raises price |

The notebook's chart plots these relative magnitudes with the coefficient's sign: positive effects extend upward, while the negative `unfurnished` effect extends downward. This is a relative coefficient-based measure, not a causal or universal measure of feature importance.


### Findings and error analysis

- Area and bathrooms have the largest relative coefficients in the selected model.
- Bedrooms are not included in the selected model after accounting for the other predictors.
- On the 164 test houses, the median absolute percentage error is about 14%, and 63% of predictions are within 20% of the observed price.
- The model tends to under-predict the most expensive houses. In the notebook's price-band analysis, which uses all 545 houses (training and test combined, so it is partly in-sample), 96% of the 52 most expensive houses (top 10% of prices) are under-predicted, by about 1.7 million price units on average. The cheaper half is slightly over-predicted.
- Residuals are right-skewed, and the model is less reliable for high-priced homes. The notebook recommends treating it as more suitable for mid-range estimates.


## Interactive calculator

The final notebook section provides an `ipywidgets` calculator. It accepts numeric property details and amenity/furnishing choices, then displays:

- A model-based price estimate and an illustrative band of plus/minus the test MAE.
- Price per square foot, comparison with the dataset average, and a percentile among observed dataset prices.
- A breakdown of the selected model's feature contributions.
- Economy and Premium example-property presets.

The calculator warns when an input is outside the training-data range. Its MAE band is a simple error illustration, not a formal confidence or prediction interval. The dataset does not establish a currency, so the calculator displays no currency symbol.


GitHub displays notebook outputs statically; it does not run the calculator's widgets. Open the notebook locally to interact with them.

## Limitations

- The dataset contains 545 listings and the evaluation uses one train/test split.
- The test split is also used to select the final model, which can make the reported comparison optimistic.
- Residuals are right-skewed, and expensive homes are often under-predicted.
- A linear model may miss nonlinear relationships and interactions between features.
- The dataset does not identify a currency, market location, or time period. Do not treat estimates as current market valuations.
- Predictions outside the training ranges are not well supported by the data.

Possible next steps include cross-validated model selection, evaluating a log-price target, and testing regularized or nonlinear models.

## Run the notebook

Python 3.10 or newer is recommended (the saved outputs were produced on Python 3.14). From the project directory:

```bash
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install dependencies and launch Jupyter:

```bash
python -m pip install numpy pandas matplotlib seaborn statsmodels scikit-learn ipywidgets jupyterlab
jupyter lab
```

Open `main.ipynb`, select the environment's Python kernel, and run the notebook from top to bottom. Keep `Housing.csv` in the same directory as the notebook. In VS Code, select the same environment as the notebook kernel.

## Project files

```text
.
├── main.ipynb       # analysis, model comparison, and calculator
├── Housing.csv      # dataset
├── README.md
└── House_Price_Prediction.pptx   # one PowerPoint summarizing the project
```

## Technologies

Python, pandas, NumPy, matplotlib, seaborn, statsmodels, scikit-learn, Jupyter, and ipywidgets.

## Acknowledgements

The housing dataset is a publicly available house-price dataset commonly distributed on Kaggle. All rights to the data remain with its original authors. A PowerPoint presentation summarizing the project is included in this repository.

---

## Author

**Swargashri Shit**

B.Tech in Information Technology  
Government College of Engineering and Ceramic Technology (GCECT), Kolkata

LinkedIn: [My Profile](https://www.linkedin.com/in/swargashri-shit-52b910376)

GitHub: [My Profile](https://github.com/swargashri2005-stack)
