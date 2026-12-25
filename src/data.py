import pandas as pd


def load_orders(path):
    """Load the CSV and return one row per order with a 'refused' label."""
    df = pd.read_csv(path, low_memory=False)

    # one row per order: keep the most expensive item
    orders = df.sort_values("item_total", ascending=False).drop_duplicates("order_id")

    # cancelled orders never reached the door
    orders = orders[orders["order_status"] != "Cancelled"].copy()

    # target: 1 = refused at the door
    orders["refused"] = (orders["order_status"] == "RTO (Returned to Origin)").astype(int)
    orders["order_datetime"] = pd.to_datetime(orders["order_datetime"])
    return orders
