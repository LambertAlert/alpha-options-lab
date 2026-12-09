"""Tests for the breakout model's alpha roll-up: permutation importance added up by alpha category.
(The Alphas by trade checks went with that tab.) Run: python test_alpha_map.py"""
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import alpha_options_lab as L

PASS, FAIL = 0, []


def check(name, cond, info=""):
    global PASS
    if cond:
        PASS += 1
        print(f"  ok   {name}")
    else:
        FAIL.append(name)
        print(f"  FAIL {name} {info}")


rng = np.random.default_rng(8)

print("the breakout model by category")
imp = pd.DataFrame({"feature": ["al_a30", "al_a4", "al_cat_MRV", "al_a42", "x_gap"], "model": "gbm", "head": "intra",
                    "auc_drop": [0.010, 0.004, 0.002, 0.001, 0.05], "input": ["#30", "#4", "MRV", "#42", "gap"]})
bc = L.ob_importance_by_category(imp, "intra")
check("permutation importance added up by category (its alphas and its score), strongest first, break inputs left out",
      bc["category"].iloc[0] == "Mean reversion" and abs(bc["auc_drop_gbm"].iloc[0] - 0.016) < 1e-12 and bc["helping"].iloc[0] == 3
      and bc["top"].iloc[0] == "#30" and len(bc) == 2 and "oversold" in bc["high_means"].iloc[0], bc)

print()
print(f"{PASS} passed, {len(FAIL)} failed" + (f": {FAIL}" if FAIL else ""))
