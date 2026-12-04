"""Reconstruct study-level quantities from the aggregate Supplementary Data 1 workbook."""
import argparse
import json
import pandas as pd


def summarize(path):
    with pd.ExcelFile(path, engine="openpyxl") as book:
        read = lambda name: pd.read_excel(book, name)
        support = read("Family support")
        annual = read("Sampling years").set_index("year")
        repeated = read("Repeat validation").query("model == 'ODSurv (proposed)'").set_index("source")
        scores = read("Score differences")
        benchmark = read("Benchmark")
        withheld = read("History withheld").set_index("model")
        depth = read("Screen transfer")
        risk = read("Risk sets").set_index("setting")
        missed = read("Missed families").set_index("depth_M")
    totals = int(support.detections.sum())
    single = int((support.detections * support.frac_1).round().sum())
    long = benchmark[benchmark.experiment.eq("extrap_h15M")].set_index("model")
    deep = depth[depth.landmark_M.eq(20)].set_index("model")
    update = scores[(scores.setting == "Deeper screen") & (scores.comparator == "w/o landmark update")].iloc[0]
    output = {
        "full_library_detections": totals, "singleton_detections": single, "singleton_percent": 100*single/totals,
        "mean_probability_any_missed_at_20M": float(missed.at[20,"any_missed_all"]),
        "annual_decline_percentage_points": {s: 100*float(annual.at[2016,s]-annual.at[2019,s]) for s in ("observed","common20")},
        "long_followup_median_M": float(risk.at["Longer follow-up","followup_median"]),
        "long_followup_OE": {m: float(long.at[m,"Obs/Exp"]) for m in ("ODSurv (proposed)","w/o cure fraction (NB)")},
        "long_followup_logloss_reduction_withheld_histories": float(withheld.at["No plateau","logloss"]-withheld.at["ODSurv (proposed)","logloss"]),
        "deep_screen_OE": float(deep.at["ODSurv (proposed)","Obs/Exp"]),
        "deep_screen_logloss_reduction_with_update": {"estimate": float(-update.logloss), "lower": float(-update.logloss_hi), "upper": float(-update.logloss_lo)},
        "repeat_validation": {}
    }
    for source, row in repeated.iterrows():
        observed = row.events / row.n
        output["repeat_validation"][source] = {"n": int(row.n),"events": int(row.events),
            "observed_percent": 100*observed,"mean_predicted_percent": 100*observed/row["Obs/Exp"]}
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", help="Supplementary_Data_1.xlsx distributed with the article.")
    print(json.dumps(summarize(parser.parse_args().workbook), indent=2))
