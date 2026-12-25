from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="COD Refusal Predictor", page_icon="📦")
saved = joblib.load(Path(__file__).parent / "model.joblib")
model, options = saved["model"], saved["options"]

st.markdown("""<h1 style='text-align:center;color:white;padding:20px;border-radius:15px;
background:linear-gradient(90deg,#FF3D7F,#B57BFF,#4D96FF)'>📦 COD Refusal Predictor</h1>""",
            unsafe_allow_html=True)

left, right = st.columns(2)
with left:
    st.subheader("🛒 Order")
    order_value = st.number_input("Order value", 1, 200000, 1500)
    items_count = st.number_input("Items", 1, 5, 1)
    coupon_discount = st.number_input("Coupon discount", 0, 5000, 0)
    discount_pct = st.slider("Discount %", 0, 90, 20)
    category = st.selectbox("Category", options["category"])
    device = st.selectbox("Device", options["device"])
    order_hour = st.slider("Order hour", 0, 23, 14)
with right:
    st.subheader("👤 Customer")
    age = st.slider("Age", 18, 70, 30)
    city_tier = st.selectbox("City tier", options["city_tier"])
    state = st.selectbox("State", options["state"])
    is_plus_member = st.selectbox("Plus member", options["is_plus_member"])
    account_age_days = st.number_input("Account age (days)", 0, 2000, 200)
    previous_orders = st.number_input("Previous orders", 0, 100, 2)
    previous_refusals = st.number_input("Previous refusals", 0, int(previous_orders), 0)

if st.button("🔮 Predict", use_container_width=True):
    row = pd.DataFrame([dict(
        order_value=order_value, items_count=items_count, coupon_discount=coupon_discount,
        discount_pct=discount_pct, age=age, previous_orders=previous_orders,
        previous_refusals=previous_refusals, account_age_days=account_age_days,
        order_hour=order_hour, city_tier=city_tier, state=state, category=category,
        device=device, is_plus_member=is_plus_member)])
    p = model.predict_proba(row)[0, 1]

    M = 0.20 * order_value
    pc, pa = p * 0.70, p * 0.10
    profits = {
        "Ship": (1 - p) * M - p * 150,
        "Confirm": (1 - pc) * M - pc * 150 - 5,
        "Advance": 0.70 * ((1 - pa) * M - pa * 150),
    }
    action = max(profits, key=profits.get)

    st.metric("Refusal probability", f"{p:.1%}")
    show = {"Ship": (st.success, "✅ Ship the parcel"),
            "Confirm": (st.warning, "💬 Confirm the order by message"),
            "Advance": (st.error, "💳 Request advance payment")}
    box, text = show[action]
    box(text)
    st.bar_chart(pd.Series(profits, name="Expected profit"), color="#B57BFF")
