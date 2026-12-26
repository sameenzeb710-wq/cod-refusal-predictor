# COD Refusal Predictor

**Know the risk before the parcel leaves.**

ML Lab project that predicts whether a Cash-on-Delivery parcel will be refused at the door, and suggests **Ship**, **Confirm** or **Advance payment**.

**Live app:** https://cod-refusal-sameen.streamlit.app

## Dataset
[India E-commerce Orders & Returns 2024-2026](https://www.kaggle.com/datasets/abirambharathisa/india-e-commerce-orders-and-returns-2024-2026) (synthetic Indian data from Kaggle).
After filtering: 20,539 COD orders, 4.9% refused.

## Method
- One row per order, cancelled orders removed
- Customer history built from earlier orders
- The state feature was removed because the data is Indian
- Time-based train/test split (80/20)
- Compared Logistic Regression, Random Forest and Gradient Boosting
- Selected Logistic Regression using a validation set
- Decision layer picks the action with the highest expected profit

## Results
| Metric (test set, class-balanced Logistic Regression) | Value |
|---|---|
| PR-AUC | 0.057 (random baseline 0.046) |
| Recall (refused) | 0.57 |
| Precision (refused) | 0.06 |

Simulated profit was about 1.2% higher than shipping every order. This depends on assumed costs and customer behaviour.

## Limitations
- The data is synthetic and Indian.
- Refusal signals are weak, so the model is only slightly better than random.
- No full street address is used.

## Run locally
Download the dataset into `data/`, then:

    pip install -r app/requirements.txt
    python src/train.py
    streamlit run app/app.py

`train.py` saves `app/model.joblib`. The deployed app uses `app/model_v2.joblib`, a copy of that output.

## Author
Sameen Zeb (016927-BEAI-F25), with guidance and code help from an AI assistant (Claude).
