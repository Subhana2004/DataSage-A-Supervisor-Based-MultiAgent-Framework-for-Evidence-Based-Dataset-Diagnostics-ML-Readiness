"""Compare several device streams without mixing their histories."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from datasage.sensor import MIN_RUN, Profile, benchmark, profile


@dataclass
class Group:
    profiles: dict[str, Profile]
    summary: pd.DataFrame
    overlap: pd.DataFrame


def compare(streams, time):
    """Profile {alias: (frame, measurement)} and count jointly missing scheduled ticks."""
    if not 2 <= len(streams) <= 6:
        raise ValueError("Compare two to six streams.")
    profiles, rows, valid = {}, [], {}
    for label, (frame, field) in streams.items():
        info = profile(frame, time, field)
        profiles[label] = info
        times = pd.DatetimeIndex(pd.to_datetime(frame[time], utc=True))
        finite = np.isfinite(frame[field].to_numpy(dtype=float, na_value=np.nan))
        valid[label] = (times.min(), times.max(), times[finite])
        rows.append({"Stream": label, "Interval": str(info.interval), "Absent rows": info.absent,
                     "Invalid": info.invalid, "Gaps": info.gaps, "Longest gap": info.longest_gap,
                     "Study readings": len(info.window)})
    pairs = []
    for i, a in enumerate(profiles):
        for b in list(profiles)[i + 1:]:
            start_a, end_a, ok_a = valid[a]
            start_b, end_b, ok_b = valid[b]
            start, end = max(start_a, start_b), min(end_a, end_b)
            step = profiles[a].interval
            if step != profiles[b].interval or start > end or (start_a - start_b) % step:
                continue
            total = int((end - start) // step) + 1
            either = ok_a.union(ok_b)
            missing = total - int(((either >= start) & (either <= end)).sum())
            pairs.append({"First": a, "Second": b, "Shared ticks": total,
                          "Both missing": missing, "Both missing %": 100 * missing / total})
    return Group(profiles, pd.DataFrame(rows), pd.DataFrame(pairs))


def compare_scores(group, loss, seed, model):
    results = []
    for label, info in group.profiles.items():
        window = info.window
        if len(window) < MIN_RUN:
            continue
        if window.iloc[:len(window) * 6 // 10].nunique() <= 1:
            continue
        scores = benchmark(window, loss, seed, model=model)
        results.append(scores.assign(Stream=label, start=window.index[0], end=window.index[-1],
                                     readings=len(window), interval_seconds=info.interval.total_seconds()))
    if not results:
        raise ValueError("No stream has enough consecutive readings with varying training data.")
    return pd.concat(results, ignore_index=True)
