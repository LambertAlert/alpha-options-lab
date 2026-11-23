"""Headless sweep of Stocks > Player card on demo data: the header, the KPIs, the percentile bars, the stretch table,
the season lines, the splits; another stock; a ticker from outside the list; and cloud mode without the ledger
section."""
import os, re, time, warnings; warnings.filterwarnings("ignore")
os.environ["LAB_SOURCE"] = "demo"
from streamlit.testing.v1 import AppTest


def E(at): return [str(e.value)[:400] for e in at.exception]
def md(at): return " ".join(m.value for m in at.markdown)
def frames(at): return [d.value for d in at.dataframe if hasattr(d.value, "columns")]
def kpi(at, label):
    for m in at.markdown:
        if f"kpi-lbl'>{label}" in m.value:
            v = re.search(r"kpi-val'>([^<]*)<", m.value)
            return v.group(1) if v else ""
    return None
def ok(at, what):
    assert not at.exception, (what, E(at))
    bad = [m.value[:300] for m in at.markdown if "warnbox" in m.value and re.search(r"(Error|Exception|Player card): ", m.value)]
    assert not bad, (what, bad)


t0 = time.time()
at = AppTest.from_file("alpha_options_lab.py", default_timeout=1800); at.run(); ok(at, "first run")
assert "Player card" in [t.label for t in at.tabs]
for lab in ("RS rating", "12-1 month", "Day-to-day AR(1)", "Snap-back half-life", "VR(5) / Hurst", "Stretch today"):
    print(lab, "->", kpi(at, lab)); assert kpi(at, lab) is not None, lab
assert "Team:" in md(at) and "Position:" in md(at) and "Style:" in md(at)
style = re.search(r"Style: <b style='color:[^']*'>([A-Z\- ]+)<", md(at))
print("style:", style.group(1) if style else None)
F = [d for d in frames(at) if "case" in d.columns and "edge" in d.columns]
assert F and len(F[0]) == 6, "the stretch table"
print(F[0].round(4).to_string())
S = [d for d in frames(at) if "season" in d.columns and "ar1" in d.columns]
assert S and S[0]["season"].iloc[0] == "Career" or (S and "Career" in set(S[0]["season"])), "season lines"
print(S[0][["season", "return", "vs_spy", "max_dd", "ar1", "ar1_t", "hurst"]].round(3).to_string())
for k in ("Up capture", "Down capture"):
    assert kpi(at, k) is not None, k
names = at.selectbox(key="pc_pick").options
at.selectbox(key="pc_pick").set_value(names[7]).run(); ok(at, "another stock")
print("second card:", names[7], kpi(at, "Day-to-day AR(1)"), kpi(at, "Snap-back half-life"))
at.text_input(key="pc_other").input("QQQ").run(); ok(at, "a ticker from outside the list")
assert "QQQ" in md(at), "the outside ticker's card"
print("outside ticker card:", kpi(at, "RS rating"), kpi(at, "Day-to-day AR(1)"))
at.text_input(key="pc_other").input("").run(); ok(at, "back to the list")
assert "How the player card works" in [e.label for e in at.expander]
print(f"local: exceptions {E(at)} | {time.time() - t0:.0f}s")
os.environ["LAB_CLOUD"] = "1"
at2 = AppTest.from_file("alpha_options_lab.py", default_timeout=1800); at2.run(); ok(at2, "cloud mode")
assert "Player card" in [t.label for t in at2.tabs] and "Its record in your Setup ledger" not in md(at2)
print(f"exceptions: [] | {time.time() - t0:.0f}s")
