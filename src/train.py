import joblib
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data import load_orders
from features import CAT, NUM, build_cod_features

DATA_PATH = "data/india_ecommerce_orders_returns.csv"


def make_model(class_weight=None):
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ])
    clf = LogisticRegression(class_weight=class_weight, max_iter=1000)
    return Pipeline([("prep", prep), ("clf", clf)])


def main():
    cod = build_cod_features(load_orders(DATA_PATH))

    # time-based split: older orders train, newer orders test
    cut = int(len(cod) * 0.8)
    train, test = cod.iloc[:cut], cod.iloc[cut:]
    X_train, y_train = train[NUM + CAT], train["refused"]
    X_test, y_test = test[NUM + CAT], test["refused"]

    # class-balanced model: used for the reported metrics
    balanced = make_model("balanced").fit(X_train, y_train)
    proba = balanced.predict_proba(X_test)[:, 1]
    print("PR-AUC:", average_precision_score(y_test, proba))
    print(classification_report(y_test, balanced.predict(X_test)))

    # unweighted model: realistic probabilities, used by the app
    final = make_model().fit(X_train, y_train)
    options = {c: sorted(train[c].unique().tolist()) for c in CAT}
    joblib.dump({"model": final, "options": options}, "app/model.joblib")


if __name__ == "__main__":
    main()
