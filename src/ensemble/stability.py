"""Exploratory validation-only seed sensitivity. Never change the formal selection."""
from statistics import mean, median, stdev

from ensemble.selection import ALGORITHMS, SEEDS, TOLERANCE, choose


def identity(row):
    return {k: row[k] for k in ("algorithm", "seed", "model_sha256")}


def grid(candidates):
    choose(candidates)  # Reject incomplete, duplicate or non-finite grids.
    if any(c["split"] != "validation" or c["threshold_mode"] != "none" for c in candidates):
        raise ValueError("Only unfiltered validation runs are eligible")
    return {(c["algorithm"], c["seed"]): c for c in candidates}


def summarize(data, seeds=SEEDS):
    rows = []
    for algorithm in ALGORITHMS:
        values = {f"seed_{s}": data[algorithm, s]["sharpe"] for s in seeds}
        scores = list(values.values())
        avg, sd = mean(scores), stdev(scores)
        rows.append(dict(algorithm=algorithm, **values, mean=avg, sd=sd, median=median(scores),
                         worst=min(scores), best=max(scores), spread=max(scores)-min(scores),
                         robust_score=avg-sd))
    return rows


def winner(rows, score):
    best = max(map(score, rows))
    return min((r for r in rows if best - score(r) <= TOLERANCE),
               key=lambda r: ALGORITHMS.index(r["algorithm"]))


def select_robust(candidates):
    data = grid(candidates)
    top = winner(summarize(data), lambda r: r["robust_score"])
    # Use an actual median observation, with seed order breaking exact ties.
    return identity(next(data[top["algorithm"], s] for s in SEEDS
                         if data[top["algorithm"], s]["sharpe"] == top["median"]))


def sensitivity(rows):
    rules = {"best_single": lambda r: r["best"], "median": lambda r: r["median"],
             "worst_seed": lambda r: r["worst"]}
    for penalty in (0, 0.5, 1, 2):
        rules[f"mean_minus_{penalty}_sd"] = lambda r, p=penalty: r["mean"] - p*r["sd"]
    results = []
    for name, score in rules.items():
        top = winner(rows, score)
        results.append(dict(rule=name, winner=top["algorithm"],
                            **{r["algorithm"]: score(r) for r in rows}))
    return results


def held_out_seeds(data):
    """Select an algorithm on two seeds, then inspect its third seed on the same dates."""
    results = []
    for held in SEEDS:
        rows = summarize(data, [s for s in SEEDS if s != held])
        for rule in ("best", "mean", "robust_score"):
            chosen = winner(rows, lambda r: r[rule])
            algo = chosen["algorithm"]
            results.append(dict(held_seed=held, rule=rule, algorithm=algo,
                                selection_score=chosen[rule], held_sharpe=data[algo, held]["sharpe"]))
    return results
