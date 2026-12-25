MARGIN = 0.20      # profit as a share of order value
LOSS = 150         # courier and packing loss on a refusal
MSG_COST = 5       # cost of a confirmation message
MSG_EFFECT = 0.30  # message lowers risk by 30%
DROP = 0.30        # 30% cancel when asked for advance
ADV_EFFECT = 0.90  # advance lowers risk by 90%


def expected_profits(order_value, p):
    """Expected profit of each action for refusal probability p."""
    m = MARGIN * order_value
    p_msg = p * (1 - MSG_EFFECT)
    p_adv = p * (1 - ADV_EFFECT)
    return {
        "Ship": (1 - p) * m - p * LOSS,
        "Confirm": (1 - p_msg) * m - p_msg * LOSS - MSG_COST,
        "Advance": (1 - DROP) * ((1 - p_adv) * m - p_adv * LOSS),
    }


def decide(order_value, p):
    """Return the action with the highest expected profit."""
    profits = expected_profits(order_value, p)
    return max(profits, key=profits.get)
