import numpy as np


def apply_notional_threshold(action, config, action_to_shares):
    """Use the v2 environment's pre-trade ledger for both buys and sells."""
    if set(config) != {"rule", "a_min"} or config["rule"] != "notional_ratio_v1":
        raise ValueError("Stage-2 simple threshold requires rule=notional_ratio_v1 and a_min")
    minimum = config["a_min"]
    if type(minimum) not in (int, float) or not 0 < minimum <= 1:
        raise ValueError("a_min must be a finite number in (0, 1]")
    requested = action_to_shares(action)
    accepted = (np.abs(action) >= minimum) & (np.abs(requested) >= 1)
    return np.where(accepted, action, np.float32(0)), {
        "threshold_mode": "simple", "accepted": accepted, "raw_requested_shares": requested,
    }


def apply_simple_threshold(action, config, hmax):
    """Filter individual asset orders in the shared environment's virtual units."""
    if set(config) != {"q_min"}:
        raise ValueError("Simple threshold requires exactly one key: q_min")
    q_min = config["q_min"]
    if type(q_min) is not int or q_min < 1:
        raise ValueError("q_min must be a positive integer")
    if isinstance(hmax, bool) or not isinstance(hmax, (int, np.integer)) or hmax < 1:
        raise ValueError("Simple threshold needs a positive integer environment hmax")

    # Match StockTradingEnv.step: multiply the float32 vector before truncating.
    requested = (action * hmax).astype(int)
    accepted = np.abs(requested) >= q_min
    return np.where(accepted, action, np.float32(0)), {
        "threshold_mode": "simple", "accepted": accepted,
    }
