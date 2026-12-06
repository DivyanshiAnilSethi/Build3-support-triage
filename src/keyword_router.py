# keyword router - bank's current rules
# usage: python src/keyword_router.py <input csv> <output csv>
# keyword router - bank's current rules
# usage: python src/keyword_router.py <input csv> <output csv>

import sys
import re
import pandas as pd

inp = sys.argv[1]
outp = sys.argv[2]

rules = pd.read_csv("client/keyword_rules.csv")
rules = rules.sort_values("order")

def get_queue(msg):
    msg = str(msg).lower()
    for i in range(len(rules)):
        pat = rules["pattern"].iloc[i]
        if re.search(pat, msg):
            return rules["queue"].iloc[i]
    return "HUMAN"

df = pd.read_csv(inp)
df["queue"] = df["text"].apply(get_queue)

df[["id", "queue"]].to_csv(outp, index=False)
print("saved to", outp)
print(df["queue"].value_counts())