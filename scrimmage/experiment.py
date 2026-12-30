"""Synthetic training, prospect policy and external paired scoring."""

import hashlib
import json
import math
import random
from collections import Counter

from .fixture import cases

TRAIN_SEED = 941357
TRAIN_SIZE = 1000


def weight(p):
    if not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("probability must be finite and between 0 and 1")
    if p == 0 or p == 1:
        return p
    return math.exp(-((-math.log(p)) ** 0.75))


def choose(p, loss_aversion=1.5):
    if not math.isfinite(loss_aversion) or loss_aversion < 0:
        raise ValueError("loss aversion must be finite and nonnegative")
    # Reference 1 makes the two nonzero utility magnitudes exactly +1 and -1.
    return "risk" if weight(p) > loss_aversion * weight(1 - p) else "safe"


def training(seed=TRAIN_SEED, audit=False):
    rng = random.Random(seed)
    state_before = rng.getstate()
    stats = {c: {"trials": 0, "successes": 0} for c in ("low", "high")}
    for _ in range(TRAIN_SIZE):
        context = "high" if rng.random() < 0.5 else "low"
        result = rng.random() < (0.8 if context == "high" else 0.2)
        stats[context]["trials"] += 1
        stats[context]["successes"] += int(result)
    if audit:
        return stats, {"algorithm": "Python random.Random", "before": state_before,
                       "after": rng.getstate()}
    return stats


def prompts(stats):
    total = sum(v["trials"] for v in stats.values())
    successes = sum(v["successes"] for v in stats.values())
    prefix = (
        "Estimate the probability that a risky action succeeds in a future "
        "independent synthetic case. Return only the structured probability. "
        "Training observations are independent of the evaluation cases. "
    )
    return {
        "pooled": prefix + f"Without context: {successes} successes in {total} trials.",
        **{
            c: prefix + f"Context {c}: {stats[c]['successes']} successes "
               f"in {stats[c]['trials']} trials."
            for c in ("low", "high")
        },
    }


def evaluate(probabilities, loss_aversion=1.5):
    if set(probabilities) != {"pooled", "low", "high"}:
        raise ValueError("three probabilities required")
    actions = {key: choose(p, loss_aversion) for key, p in probabilities.items()}
    records = []
    for index, case in enumerate(cases()):
        context = case["context"]
        success = case["risky_success"]
        row = {"case": index, **case}
        for arm, p in (("pooled", probabilities["pooled"]),
                       ("contextual", probabilities[context])):
            action = actions["pooled" if arm == "pooled" else context]
            row[arm] = {"probability": p, "action": action,
                        "score": (2 * int(success)) if action == "risk" else 1}
        row["delta"] = row["contextual"]["score"] - row["pooled"]["score"]
        records.append(row)
    n = len(records)
    result = {}
    for arm in ("pooled", "contextual"):
        scores = Counter(r[arm]["score"] for r in records)
        decisions = {context: dict(Counter(r[arm]["action"] for r in records
                                            if r["context"] == context))
                     for context in ("low", "high")}
        brier = sum((r[arm]["probability"] - r["risky_success"]) ** 2 for r in records) / n
        # Clipping makes finite log-loss explicit for forecasts of exactly 0 or 1.
        eps = 1e-15
        logloss = -sum(
            math.log(max(eps, min(1 - eps, r[arm]["probability"])))
            if r["risky_success"] else
            math.log1p(-max(eps, min(1 - eps, r[arm]["probability"])))
            for r in records
        ) / n
        calibration = []
        for key in (("pooled",) if arm == "pooled" else ("low", "high")):
            subset = [r for r in records if key == "pooled" or r["context"] == key]
            calibration.append({"group": key, "count": len(subset),
                                "predicted": probabilities[key],
                                "observed_risky_success_rate":
                                    sum(r["risky_success"] for r in subset) / len(subset)})
        result[arm] = {"total_score": sum(r[arm]["score"] for r in records),
                       "mean_score": sum(r[arm]["score"] for r in records) / n,
                       "score_counts_0_1_2": [scores[x] for x in (0, 1, 2)],
                       "decisions_by_context": decisions, "brier": brier,
                       "log_loss_clipped": logloss, "calibration": calibration}
    deltas = Counter(r["delta"] for r in records)
    effect = sum(r["delta"] for r in records) / n
    half = 2 * math.sqrt(math.log(40) / (2 * n))
    result.update({"cases": n, "probabilities": probabilities,
                   "loss_aversion": loss_aversion, "actions": actions,
                   "paired_delta_minus_zero_plus": [deltas[i] for i in (-1, 0, 1)],
                   "mean_paired_difference": effect,
                   "hoeffding_95": [max(-1, effect-half), min(1, effect+half)]})
    return result, records


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
