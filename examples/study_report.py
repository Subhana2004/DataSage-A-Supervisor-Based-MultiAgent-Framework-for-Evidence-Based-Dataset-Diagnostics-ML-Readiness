"""Render the DataSage sensor study. Requires reportlab and the study CSVs."""
from pathlib import Path
import argparse

import pandas as pd
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen.canvas import Canvas

INK, TEAL, GREY, RUST = "#142E45", "#00776B", "#455E70", "#AD4826"
NAMES = {
    "air/T": "Air / temperature",
    "air/RH": "Air / humidity",
    "appliances/T1": "Home / temperature",
    "appliances/RH_1": "Home / humidity",
    "occupancy/Temperature": "Office / temperature",
    "occupancy/CO2": "Office / CO2",
}


def render(folder):
    scores = pd.read_csv(folder / "scores.csv")
    contrasts = pd.read_csv(folder / "contrasts.csv")
    fixed = scores[(scores["Loss %"] == 20) & (scores.Recovery == "Last reading")]
    wide = fixed.pivot(index=["stream", "Model"], columns="Scenario", values="Forecast RMSE")
    increases = wide.Outage / wide["Random loss"] - 1
    keys = ["stream", "Model", "Scenario", "Loss %"]
    chosen = scores[scores.Selected].merge(scores[scores.Recovery == "Last reading"],
                                           on=keys, validate="one_to_one")
    delta = chosen["Forecast RMSE_x"] - chosen["Forecast RMSE_y"]
    if len(wide) != 18 or len(contrasts) != 18 or len(chosen) != 360:
        raise ValueError("Expected the complete six-stream study")
    c = Canvas(str(folder / "DataSage-study.pdf"), pagesize=(612, 792), invariant=1)
    c.setTitle("DataSage | How missing sensor readings affect forecasts")
    c.setAuthor("DataSage")

    def label(x, y, msg, size=10, color=INK, bold=False, right=False):
        c.setFillColor(HexColor(color))
        c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        (c.drawRightString if right else c.drawString)(x, 792-y, str(msg))

    def rect(x, y, w, h, color):
        c.setFillColor(HexColor(color))
        c.rect(x, 792-y-h, w, h, stroke=0, fill=1)

    def para(y, msg, size=11):
        for line in simpleSplit(msg, "Helvetica", size, 518):
            label(46, y, line, size)
            y += size+4
        return y

    def page(i, title):
        rect(0, 0, 612, 6, TEAL)
        label(46, 42, "DATASAGE    /    SENSOR RELIABILITY", 10, TEAL, True)
        label(566, 42, "EXPERIMENTAL STUDY     %02d / 02" % i, 9, GREY, True, True)
        label(46, 86, title, 24, INK, True)
        rect(46, 748, 520, 1, "#CBD9DD")
        label(46, 766, "UCI Machine Learning Repository   /   Real measurements with simulated disruptions", 9, GREY)

    page(1, "When a gap is more than a missing value")
    para(116, "Does a single long outage cause more forecast error than scattered losses? We hid the same number of readings in each case and filled every gap with the last available reading.")
    label(46, 179, f"{int((increases > 0).sum())} of 18", 29, TEAL, True)
    para(202, "signal and model combinations had higher pooled forecast error during an outage at 20% loss. The size of the increase varied widely across the six signals.")
    label(46, 255, "Outage error relative to random loss", 15, INK, True)
    label(46, 274, "Linear autoregression   /   30 trials   /   Next-reading RMSE in the units shown", 10, GREY)
    for x, title in [(46,"Signal"), (190,"Outage / random"), (437,"Random"), (502,"Outage"), (563,"Unit")]:
        label(x, 302, title, 9, GREY, True, x>200)
    for i, key in enumerate(NAMES):
        row = wide.loc[(key, "Linear AR")]
        ratio = row.Outage / row["Random loss"]
        y = 326 + 32*i
        label(46, y, NAMES[key])
        rect(190, y-9, 170, 10, "#E5EFF0")
        rect(190, y-9, 170 * ratio / 10, 10, TEAL)
        rect(207, y-12, 1, 16, INK)
        label(366, y, f"{ratio:.1f}x", 9, TEAL, True)
        for x, num in [(437, row["Random loss"]), (502, row.Outage)]:
            label(x, y, f"{num:.3f}", right=True)
        label(563, y, ("°C", "%RH", "°C", "%RH", "°C", "ppm")[i], 9, GREY, right=True)
    label(46, 515, "The vertical mark denotes equal errors (1x). Small random-loss errors can magnify ratios.", 9, GREY)
    label(46, 555, "What changed since the pilot?", 15, INK, True)
    para(578, f"On hourly air temperature, the original five trials showed a 39% increase. Expanding to 30 trials, including those five, gave a {increases.loc[('air/T', 'Linear AR')]:.1%} increase. The conclusion held for this window, but the estimate depended on where the outage fell.")
    label(46, 651, "How to read the result", 15, INK, True)
    para(674, "A long gap forces the same last reading to stand in for many later values. A new reading can interrupt that drift under scattered loss. The study measures this effect on fixed sensor histories. It cannot tell us why real readings went missing.")
    c.showPage()

    page(2, "When does adaptive recovery help?")
    para(117, "We selected the recovery method with the lowest validation error for each scenario. On later data, we compared it with always using the last reading. Each setting counts once.")
    outcomes = [(delta < 0, "Lower error", TEAL), (delta == 0, "Tie", GREY), (delta > 0, "Higher error", RUST)]
    for i, (mask, name, color) in enumerate(outcomes):
        label(46+175*i, 189, int(mask.sum()), 25, color, True)
        label(46+175*i, 207, name, 10, color, True)
    for i, name in enumerate(["Random loss", "Outage", "Delayed", "Reduced sampling"]):
        y = 246 + i*27
        label(46, y, name)
        x = 169
        for mask, _, color in outcomes:
            count = int((mask & (chosen.Scenario == name)).sum())
            rect(x, y-12, count*4.4, 17, color)
            label(x+count*2.2-5, y, count, 9, "#FFFFFF", True)
            x += count*4.4
    para(363, "Selection was least reliable during outages. Compare against a last-reading baseline on several time windows before choosing a recovery rule for deployment.")
    label(46, 420, "Design and statistical checks", 15, INK, True)
    para(443, "Each signal contributed up to 3,000 consecutive readings. The first 60% trained the models, the next 20% selected recovery, and the final 20% measured performance. Forecasts used linear autoregression, persistence or quadratic ridge. Recovery used a training mean, the last reading, autoregression or five nearest neighbours.")
    para(516, "We tested 5%, 10%, 20%, 30% and 50% loss. At 20%, each signal and model had 30 paired trials. The other rates had five trials each. We used an exact two-sided sign test for each of the 18 outage comparisons and corrected for multiple tests using Holm's method.")
    air = contrasts[(contrasts.stream == "air/T") & (contrasts.model == "Linear AR")].iloc[0]
    para(577, f"The largest adjusted p-value was {contrasts.holm_p.max():.2g}. For hourly air temperature, the mean paired RMSE increase was {air.difference:.3f} °C (95% bootstrap interval {air.low:.3f} to {air.high:.3f} °C). This interval covers simulated loss placement only. The signals and models are not independent sites.")
    label(46, 662, "Data and reproducibility", 14, INK, True)
    para(684, "UCI Air Quality (10.24432/C59K5F), Appliances Energy Prediction (10.24432/C5VC8G) and Occupancy Detection (10.24432/C5X01N). See research/README.md for source attribution, methods, paired tests and reproduction instructions. Seed 42.", 10)
    c.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    render(parser.parse_args().folder)
