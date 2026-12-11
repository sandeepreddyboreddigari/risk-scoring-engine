"""Deterministic business rule engine producing a score and explainable reason codes."""

from typing import Tuple


def evaluate_rules(
    amount: float,
    hour_of_day: int,
    is_new_device: bool,
    is_international: bool,
    txns_last_hour: int,
    account_age_days: int,
) -> Tuple[int, list[str]]:
    """Evaluate transaction against configurable fraud rules.

    Returns:
        Tuple of (rule_score capped at 100, list of triggered reason codes).
    """
    score = 0
    reasons: list[str] = []

    if amount >= 50000:
        score += 35
        reasons.append("HIGH_TRANSACTION_AMOUNT")
    elif amount >= 20000:
        score += 15
        reasons.append("ELEVATED_AMOUNT")

    if is_new_device:
        score += 25
        reasons.append("NEW_DEVICE_DETECTED")

    if is_international:
        score += 25
        reasons.append("INTERNATIONAL_TRANSACTION")

    if txns_last_hour >= 5:
        score += 30
        reasons.append("HIGH_VELOCITY_TXNS")

    if 0 <= hour_of_day <= 5:
        score += 15
        reasons.append("UNUSUAL_NIGHT_HOUR")

    if account_age_days < 30:
        score += 20
        reasons.append("NEW_ACCOUNT_UNDER_30_DAYS")

    return min(score, 100), reasons
