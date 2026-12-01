import numpy as np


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
