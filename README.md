# COD Refusal Predictor

ML Lab project that predicts whether a Cash-on-Delivery parcel will be refused at the door, and suggests **Ship**, **Confirm** or **Advance payment**.

**Live app:** https://cod-refusal-sameen.streamlit.app

## Dataset
[India E-commerce Orders & Returns 2024-2026](https://www.kaggle.com/datasets/abirambharathisa/india-e-commerce-orders-and-returns-2024-2026) (synthetic data from Kaggle).
After filtering: 20,539 COD orders, 4.9% refused.

## Method
- One row per order, cancelled orders removed
- Customer history built from earlier orders
- Time-based train/test split (80/20)
- Compared Logistic Regression, Random Forest and Gradient Boosting
- Selected Logistic Regression using a validation set
- Decision layer picks the action with the highest expected profit

## Results
| Metric (test set, class-balanced Logistic Regression) | Value |
|---|---|
| PR-AUC | 0.063 (random baseline 0.046) |
| Recall (refused) | 0.58 |
| Precision (refused) | 0.06 |

Simulated profit was about 1.2% higher than shipping every order. This depends on assumed costs and customer behaviour.

## Limitations
- The data is synthetic.
- Refusal signals are weak, so the model is only slightly better than random.
- No full street address is available, only city, state and city tier.

## Run locally
    pip install -r app/requirements.txt
    streamlit run app/app.py

## Author
Sameen Zeb (016927-BEAI-F25)
