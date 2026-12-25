from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="COD Refusal Predictor", page_icon="📦")
saved = joblib.load(Path(__file__).parent / "model_v2.joblib")
model, options = saved["model"], saved["options"]

st.markdown("""
<div style="background:#1F4D3A;border-bottom:6px solid #C9A227;border-radius:14px;padding:26px 28px;margin-bottom:16px">
<div style="color:#C9A227;font-size:13px;font-weight:700;letter-spacing:2px">MACHINE LEARNING LAB PROJECT</div>
<div style="color:#FFFFFF;font-family:Georgia,serif;font-size:34px;font-weight:700;line-height:1.2;margin:8px 0">Cash-on-Delivery Refusal Predictor</div>
<div style="color:#C9A227;font-family:Georgia,serif;font-style:italic;font-size:17px">Know the risk before the parcel leaves.</div>
<div style="color:#FFFFFF;font-size:14px;margin-top:18px;line-height:1.7">
<b>Sameen Zeb</b> &nbsp;|&nbsp; Reg. No. 016927-BEAI-F25<br>
Machine Learning Lab &nbsp;|&nbsp; B.Tech Artificial Intelligence (F25) &nbsp;|&nbsp; IIUI</div>
</div>""", unsafe_allow_html=True)

predict_tab, charts_tab = st.tabs(["🔮 Predict", "📊 Project charts"])

with charts_tab:
    reports = Path(__file__).parent.parent / "reports"
    for name, caption in [("refusal_chart.png", "Accepted and refused orders"),
                          ("eda_green.png", "Refusal rate by group"),
                          ("decision_chart.png", "Decisions and simulated profit")]:
        st.image(str(reports / name), caption=caption)

with predict_tab:
    st.info("Trained on synthetic Indian e-commerce data from Kaggle.")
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
        is_plus_member = st.selectbox("Plus member", options["is_plus_member"])
        account_age_days = st.number_input("Account age (days)", 0, 2000, 200)
        previous_orders = st.number_input("Previous orders", 0, 100, 2)
        previous_refusals = st.number_input("Previous refusals", 0, int(previous_orders), 0)

    if st.button("🔮 Predict", type="primary"):
        row = pd.DataFrame([dict(
            order_value=order_value, items_count=items_count, coupon_discount=coupon_discount,
            discount_pct=discount_pct, age=age, previous_orders=previous_orders,
            previous_refusals=previous_refusals, account_age_days=account_age_days,
            order_hour=order_hour, city_tier=city_tier, category=category,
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
        st.bar_chart(pd.Series(profits, name="Expected profit"), color="#C9A227")
