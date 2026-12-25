"""Optional Studio panel. Only aggregate scores are exported."""
import numpy as np
import pandas as pd

from datasage.sensor import MIN_RUN, benchmark, profile, suggest


def sensor_sample():
    ticks = np.arange(720)
    signal = 21 + 4 * np.sin(ticks * np.pi / 72) + np.random.default_rng(42).normal(0, .3, len(ticks))
    data = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=len(ticks), freq="10min"),
        "sensor_id": "A01", "temperature": signal.round(2),
    })
    data.loc[100:103, "temperature"] = np.nan
    return data.drop(index=[25, 26]).to_csv(index=False).encode()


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
            selected = st.selectbox("Device", list(ids))
            frame = frame.loc[frame[device] == selected]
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
        left, right = st.columns(2)
        loss = left.select_slider("Unavailable at deadline (%)", [5, 10, 20, 30, 50], value=20)
        seed = int(right.number_input("Random seed", 0, 1000000, 42))
        key = (fingerprint, time, device, selected, value, loss, seed)
        if st.button("Compare disruptions", type="primary"):
            try:
                with st.spinner("Testing recovery methods on later readings…"):
                    result = benchmark(window, loss, seed)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                st.warning(str(exc))
                return
            st.session_state["sensor_result"] = (key, result)
        last_key, result = st.session_state.get("sensor_result", (None, None))
        if key != last_key:
            return

        st.subheader("Next-reading forecast error")
        st.caption("Lower is better. Random loss, one outage, two-tick delays and reduced sampling "
                   "hide equal numbers of readings. Each scenario runs five times.")
        st.bar_chart(result.pivot(index="Scenario", columns="Recovery", values="Forecast RMSE"), stack=False)
        st.write("Suggested recovery by scenario")
        st.caption("Selected on validation data. RMSE change compares later test errors with the clean forecast. "
                   "Positive values mean more error. These simulations do not diagnose the observed gaps.")
        st.dataframe(result.loc[result.Selected, ["Scenario", "Recovery", "Forecast RMSE",
                                                  "Clean RMSE", "RMSE change"]].round(4), hide_index=True)
        with st.expander("All scores and experiment details"):
            st.write("Chronological split: 60% training, 20% validation, 20% testing. "
                     "The same three-lag linear model forecasts the next reading for every method. "
                     "Recovery MAE uses only hidden readings at their original deadlines.")
            st.dataframe(result.round(5), hide_index=True)
        export = result.assign(source_sha256=fingerprint, interval_seconds=info.interval.total_seconds(),
                               start=window.index[0], end=window.index[-1], readings=len(window),
                               absent=info.absent, invalid=info.invalid, longest_gap=info.longest_gap)
        st.download_button("Download sensor results", export.to_csv(index=False).encode(),
                           "sensor-reliability.csv", "text/csv")
