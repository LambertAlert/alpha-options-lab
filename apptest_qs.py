"""Headless sweep of the Quantified Strategies additions on demo data: RS 8-week's presets and columns."""
import os, re, time, warnings; warnings.filterwarnings("ignore")
os.environ["LAB_SOURCE"] = "demo"
from streamlit.testing.v1 import AppTest


def E(at): return [str(e.value)[:400] for e in at.exception]
def md(at): return " ".join(m.value for m in at.markdown)
def frames(at): return [d.value for d in at.dataframe if hasattr(d.value, "columns")]
def kpi(at, label):
    for m in at.markdown:
        if f"kpi-lbl'>{label}" in m.value:
            v = re.search(r"kpi-val'>([^<]*)<", m.value); s = re.search(r"kpi-sub'>([^<]*)<", m.value)
            return (v.group(1) if v else "", s.group(1) if s else "")
    return None
def ok(at, what):
    assert not at.exception, (what, E(at))


t0 = time.time()
at = AppTest.from_file("alpha_options_lab.py", default_timeout=1800); at.run(); ok(at, "first run")
at.radio(key="rs8_src").set_value("universe").run(); ok(at, "rs8 universe")
for pre in ("dip", "stretch", "atr3"):
    at.radio(key="rs8_preset").set_value(pre).run(); ok(at, pre)
R8 = [d for d in frames(at) if "ext21_atr" in d.columns]
print("rs8 columns:", bool(R8), "| rows:", len(R8[0]) if R8 else 0)
print("exceptions:", E(at), f"| {time.time() - t0:.0f}s")
