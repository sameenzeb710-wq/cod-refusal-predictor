import pandas as pd

NUM = ["order_value", "items_count", "coupon_discount", "discount_pct", "age",
       "previous_orders", "previous_refusals", "account_age_days", "order_hour"]
CAT = ["city_tier", "state", "category", "device", "is_plus_member"]


def build_cod_features(orders):
    """Add customer history, then keep only Cash on Delivery orders."""
    orders = orders.sort_values(["customer_id", "order_datetime"]).copy()

    # history uses only EARLIER orders, to avoid leakage
    group = orders.groupby("customer_id")
    orders["previous_orders"] = group.cumcount()
    orders["previous_refusals"] = group["refused"].cumsum() - orders["refused"]

    cod = orders[orders["payment_method"] == "Cash on Delivery"].copy()
    signup = pd.to_datetime(cod["signup_date"])
    cod["account_age_days"] = (cod["order_datetime"] - signup).dt.days
    cod["order_hour"] = cod["order_datetime"].dt.hour
    return cod.sort_values("order_datetime")
