"""Champion/challenger gate, frozen 2026-12-24 before any month was scored.

A challenger trained on the newest month replaces the champion only if, on the newest month's validation clients:
1. its Gini is at most 0.01 below the champion's, and
2. its Hosmer–Lemeshow p is at least 0.05, and
3. it improves something: a higher Gini, or the champion fails calibration (HL p < 0.05).
The scorecard fit already forbids negative WoE coefficients, so monotonicity holds by construction.
"""
MAX_GINI_LOSS, MIN_HL_P = 0.01, 0.05


def decide(champion, challenger):
    """Each argument: {"gini": float, "hl_p": float}. Returns (promote, reason)."""
    if challenger["gini"] < champion["gini"] - MAX_GINI_LOSS:
        return False, f"Gini {challenger['gini']:.3f} vs champion {champion['gini']:.3f}"
    if challenger["hl_p"] < MIN_HL_P:
        return False, f"challenger fails calibration (HL p {challenger['hl_p']:.3f})"
    if challenger["gini"] > champion["gini"]:
        return True, f"higher Gini ({challenger['gini']:.3f} vs {champion['gini']:.3f})"
    if champion["hl_p"] < MIN_HL_P:
        return True, f"champion fails calibration (HL p {champion['hl_p']:.3f})"
    return False, "no improvement"
