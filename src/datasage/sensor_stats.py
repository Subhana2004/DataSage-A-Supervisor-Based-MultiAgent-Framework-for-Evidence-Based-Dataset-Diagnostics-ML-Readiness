"""Conditional inference over simulated mask placements, not independent sites."""
import numpy as np
import pandas as pd
from scipy.stats import binomtest


def contrasts(detail):
    """At 20% loss, compare outage vs random placement using identical last-value fill."""
    data = detail[(detail["Loss %"] == 20) & (detail.Recovery == "Last reading")]
    rows = []
    for (stream, model), group in data.groupby(["stream", "Model"]):
        pair = group.pivot(index="trial", columns="Scenario", values="rmse")[["Random loss", "Outage"]]
        if not np.isfinite(pair.values).all():
            raise ValueError("Unpaired trial")
        delta = (pair.Outage - pair["Random loss"]).to_numpy()
        samples = np.random.default_rng(2027).choice(delta, (10000, len(delta)))
        low, high = np.quantile(samples.mean(axis=1), [.025, .975])
        positive, count = int((delta > 0).sum()), np.count_nonzero(delta)
        rows.append(dict(stream=stream, model=model, trials=len(delta), positive=positive,
                         ties=len(delta)-count, difference=delta.mean(), low=low, high=high,
                         p=binomtest(positive, count).pvalue if count else 1.0))
    result = pd.DataFrame(rows).sort_values("p")
    result["holm_p"] = (result.p * np.arange(len(rows), 0, -1)).cummax().clip(upper=1)
    return result.sort_values(["stream", "model"])
