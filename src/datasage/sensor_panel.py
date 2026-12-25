"""Optional Studio panel. Only aggregate scores are exported."""
import numpy as np
import pandas as pd

from datasage.sensor_group import compare, compare_scores
from datasage.sensor import MIN_RUN, MODELS, experiment, profile, suggest
from datasage.sensor_stats import contrasts


def sensor_sample(multiple=False):
    ticks = np.arange(720)
    signal = 21 + 4 * np.sin(ticks * np.pi / 72) + np.random.default_rng(42).normal(0, .3, len(ticks))
    data = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=len(ticks), freq="10min"),
        "sensor_id": "A01", "temperature": signal.round(2),
    })
    data.loc[100:103, "temperature"] = np.nan
    data = data.drop(index=[25, 26])
    if multiple:
        other = data.assign(sensor_id="B02", temperature=(signal[data.index] * .85 + 4).round(2))
        other.loc[102:105, "temperature"] = np.nan
        data = pd.concat([data, other], ignore_index=True)
    return data.to_csv(index=False).encode()


def render_sensor_panel(st, frame, fingerprint):
    time, device, fields, suggested = suggest(frame)
    if not fields or len(frame.columns) < 2:
        return
    with st.expander("Sensor reliability · optional", expanded=suggested):
        if not st.checkbox("Analyse sensor readings", value=suggested, key="sensor_" + fingerprint):
            st.caption("Enable for regularly sampled numeric measurements with dated timestamps.")
            return
        st.caption("Check the mapping below. Standard diagnostics remain available independently.")
        a, b, c = st.columns(3)
        columns = list(frame.columns)
        time = a.selectbox("Timestamp", columns, index=columns.index(time) if time is not None else 0)
        device = b.selectbox("Device column", [None] + columns,
                             index=([None] + columns).index(device),
                             format_func=lambda x: "Single stream" if x is None else str(x))
        numeric = [v for v in frame.select_dtypes(include="number") if v not in (time, device)]
        if not numeric or time == device:
            st.warning("Select distinct timestamp, device and numeric reading fields.")
            return
        value = c.selectbox("Reading", numeric, index=numeric.index(fields[0]) if fields[0] in numeric else 0)
        selected = None
        if device is not None:
            ids = frame[device].dropna().unique()
            if not 1 <= len(ids) <= 1000:
                st.warning("Choose a device column with 1–1,000 distinct IDs.")
                return
            if len(ids) > 1 and st.checkbox("Compare devices"):
                choices = st.multiselect("Devices", list(ids), default=list(ids[:2]), max_selections=6)
                streams = {f"S{i}": (frame.loc[frame[device] == key], value)
                           for i, key in enumerate(choices, 1)}
                _group_panel(st, streams, time, choices, (fingerprint, device, value))
                return
            selected = st.selectbox("Device", list(ids))
            frame = frame.loc[frame[device] == selected]
        elif len(numeric) > 1 and st.checkbox("Compare measurement columns"):
            choices = st.multiselect("Measurements", numeric, default=numeric[:2], max_selections=6)
            streams = {f"S{i}": (frame, field) for i, field in enumerate(choices, 1)}
            _group_panel(st, streams, time, choices, (fingerprint, None, None))
            return
        try:
            info = profile(frame, time, value)
        except (ValueError, TypeError, OverflowError) as exc:
            st.warning(str(exc))
            return

        cols = st.columns(4)
        cols[0].metric("Expected interval", str(info.interval).removeprefix("0 days "))
        cols[1].metric("Absent rows", info.absent)
        cols[2].metric("Invalid or empty", info.invalid)
        cols[3].metric("Longest gap", f"{info.longest_gap} ticks")
        st.caption(f"{info.gaps} observed gaps. Missing readings alone cannot identify a network failure.")
        window = info.window
        if len(window) < MIN_RUN:
            st.info(f"Longest complete run: {len(window)}. Simulations need at least {MIN_RUN} consecutive readings.")
            return
        st.write(f"Experiment window · {len(window)} uninterrupted readings")
        st.line_chart(window.rename("Reading"), height=170)
        st.caption("First 3,000 points at most from the longest complete run. Simulations leave your data unchanged.")
        model = st.selectbox("Forecast model", MODELS)
        left, right = st.columns(2)
        loss = left.select_slider("Unavailable at deadline (%)", [5, 10, 20, 30, 50], value=20)
        seed = int(right.number_input("Random seed", 0, 1000000, 42))
        study = loss == 20 and st.checkbox(
            "Research mode · 30 trials with uncertainty estimates",
            help="Compare one outage with random losses using last-reading recovery. This takes longer.",
        )
        key = (fingerprint, time, device, selected, value, loss, seed, model, study)
        if st.button("Compare disruptions", type="primary"):
            try:
                with st.spinner("Testing recovery methods on later readings…"):
                    result, trials = experiment(window, loss, seed, 30 if study else 5, (model,))
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                st.warning(str(exc))
                return
            st.session_state["sensor_result"] = (key, result, trials)
        last_key, result, trials = st.session_state.get("sensor_result", (None, None, None))
        if key != last_key:
            return

        st.subheader("Next-reading forecast error")
        st.caption("Lower is better. Random loss, one outage, two-tick delays and reduced sampling "
                   f"hide equal numbers of readings. Each scenario runs {result['Trials'].iloc[0]} times.")
        st.bar_chart(result.pivot(index="Scenario", columns="Recovery", values="Forecast RMSE"), stack=False)
        if study:
            row = contrasts(trials.assign(stream="Selected stream")).iloc[0]
            st.write("Outage vs random loss · same last-reading recovery")
            st.write(f"An outage gave higher error in {row.positive} of 30 trials. "
                     f"Mean paired RMSE difference: {row.difference:+.4g} "
                     f"(95% bootstrap interval {row.low:+.4g} to {row.high:+.4g}).")
            st.caption(f"Two-sided sign test p = {row.p:.3g}. Uncertainty covers simulated gap "
                       "locations on this window only. No adjustment across separate dashboard runs.")
            st.download_button("Download trial scores", trials.to_csv(index=False).encode(),
                               "sensor-trials.csv", "text/csv")
        st.write("Suggested recovery by scenario")
        st.caption("Selected on validation data. RMSE change compares later test errors with the clean forecast. "
                   "Positive values mean more error. These simulations do not diagnose the observed gaps.")
        st.dataframe(result.loc[result.Selected, ["Scenario", "Recovery", "Forecast RMSE",
                                                  "Clean RMSE", "RMSE change"]].round(4), hide_index=True)
        with st.expander("All scores and experiment details"):
            st.write("Chronological split: 60% training, 20% validation, 20% testing. "
                     "The selected model forecasts the next reading for every method. "
                     "Recovery MAE uses only hidden readings at their original deadlines. Offline interpolation uses future data and is excluded from model selection.")
            st.dataframe(result.round(5), hide_index=True)
        export = result.assign(source_sha256=fingerprint, interval_seconds=info.interval.total_seconds(),
                               start=window.index[0], end=window.index[-1], readings=len(window),
                               absent=info.absent, invalid=info.invalid, longest_gap=info.longest_gap)
        st.download_button("Download sensor results", export.to_csv(index=False).encode(),
                           "sensor-reliability.csv", "text/csv")


def _group_panel(st, streams, time, choices, source):
    if len(streams) < 2:
        st.info("Choose at least two streams.")
        return
    try:
        group = compare(streams, time)
    except (ValueError, TypeError, OverflowError) as exc:
        st.warning(str(exc))
        return
    st.text("  ·  ".join(f"{alias} = {key}" for alias, key in zip(streams, choices)))
    st.dataframe(group.summary, hide_index=True)
    st.caption("Pairs are compared only on matching schedules within their common time range. "
               "Simultaneous gaps do not establish a shared cause.")
    if group.overlap.empty:
        st.info("No aligned stream pairs.")
    else:
        st.dataframe(group.overlap, hide_index=True)
        st.download_button("Download shared gaps", group.overlap.to_csv(index=False).encode(),
                           "shared-gaps.csv", "text/csv")
    st.caption("Each stream is evaluated independently in its original units. "
               "Only varying training segments with 120+ total readings qualify. "
               "Exports use the aliases above in place of device identifiers.")
    model = st.selectbox("Forecast model", MODELS)
    loss = st.select_slider("Unavailable at deadline (%)", [5, 10, 20, 30, 50], value=20)
    seed = int(st.number_input("Random seed", 0, 1000000, 42))
    key = (source, time, tuple(choices), loss, seed, model)
    if st.button("Compare streams", type="primary"):
        try:
            with st.spinner("Comparing recovery across streams…"):
                result = compare_scores(group, loss, seed, model)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            st.warning(str(exc))
            return
        st.session_state["sensor_group"] = (key, result)
    previous, result = st.session_state.get("sensor_group", (None, None))
    if previous != key:
        return
    skipped = set(streams) - set(result.Stream)
    if skipped:
        st.warning("Skipped short or constant streams: " + ", ".join(sorted(skipped)))
    st.write("Recovery selected on validation data · test errors")
    st.dataframe(result.loc[result.Selected, ["Stream", "Scenario", "Recovery", "Clean RMSE",
                                              "Forecast RMSE", "RMSE change"]].round(5), hide_index=True)
    export = result.assign(source_sha256=source[0])
    st.download_button("Download all comparisons", export.to_csv(index=False).encode(),
                       "stream-comparisons.csv", "text/csv")
