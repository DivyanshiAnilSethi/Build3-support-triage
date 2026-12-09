#chart - score every sweep file with the client's accept.py and draw the trade-off
# usage: python src/chart.py   (run python src/baseline.py --sweep first)

import glob
import json
import subprocess
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = []
for f in sorted(glob.glob("results/val/sweep/baseline_t*_f*.csv")):
    name = f.split("baseline_t")[1].replace(".csv", "")
    thr = float(name.split("_f")[0])
    fp = float(name.split("_f")[1])
    js = f.replace(".csv", ".json")
    subprocess.run([sys.executable, "client/accept.py", "score", "--gold", "data/splits/val.csv",
                    "--pred", f, "--out", js], capture_output=True, check=True)
    r = json.load(open(js))
    rows.append({
        "threshold": thr,
        "fraud_rule": fp,
        "fraud_wrong": r["fraud_missed"],
        "oos_auto": r["oos_auto"],
        "misroute_pct": round(100 * r["mis"] / r["auto"], 2) if r["auto"] else 0,
        "auto_pct": round(100 * r["auto"] / r["n"], 2),
        "cost": round(r["cost"]),
        "all_pass": r["all_terms_pass"],
    })

table = pd.DataFrame(rows).sort_values(["fraud_rule", "threshold"])
table.to_csv("results/baseline_tradeoff.csv", index=False)
print(table.to_string(index=False))

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
for fp, g in table.groupby("fraud_rule"):
    label = "no fraud rule" if fp == 0 else "fraud rule %s" % fp
    ax[0].plot(g["threshold"], g["cost"], marker="o", label=label)
    ax[1].plot(g["threshold"], g["auto_pct"], marker="o", label=label)
    ax[2].plot(g["threshold"], g["fraud_wrong"], marker="o", label=label)

ax[0].axhline(12000, color="red", linestyle="--")
ax[0].set_title("Cost per 1,000 messages (limit Rs 12,000)")
ax[1].axhline(70, color="red", linestyle="--")
ax[1].set_title("% auto-routed (at least 70%)")
n_fraud = r["fraud"]
ax[2].axhline(int(n_fraud * 4 / 240), color="red", linestyle="--")
ax[2].set_title("Fraud messages in a wrong queue (limit %d of %d)" % (int(n_fraud * 4 / 240), n_fraud))
for a in ax:
    a.set_xlabel("confidence threshold")
ax[0].legend(fontsize=8)

plt.tight_layout()
plt.savefig("results/baseline_tradeoff.png", dpi=120)
print("saved results/baseline_tradeoff.png and results/baseline_tradeoff.csv")
