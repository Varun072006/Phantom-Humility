"""Builds the 2-page submission PDF from results/*.json.

  python paper/build_report.py           draft: always builds, stamps "DRAFT" on the page
  python paper/build_report.py --final   refuses unless every experiment is complete and
                                   the prose in report_text.py has no placeholders

Rendering: Microsoft Edge in headless mode (already installed; nothing is downloaded).
"""
import base64
import html
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import report_data as D
import report_figs as F
import report_text as T

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
BUILD = ROOT / "paper" / "build"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
PDF = ROOT / "paper" / "Phantom-Humility-writeup.pdf"
SEEDS_E1, SEEDS_LOOP = 3, 1  # loops: one seed, disclosed in PREREGISTRATION.md


def completeness():
    problems = []
    e1 = D.e1()
    for rule in ("per_problem", "pooled"):
        for K in (2, 8, 32):
            n = len(e1.get((rule, K), []))
            if n < SEEDS_E1:
                problems.append(f"E1 {rule} K={K}: {n}/{SEEDS_E1} seeds")
    L = D.loops()
    for rule, sched in (("per_problem", "2-4-8-16-32"), ("pooled", "2-4-8-16-32"), ("per_problem", "8-8-8-8-8")):
        if True:
            n = len([s for s in L.get((rule, sched), []) if len(s) == 5])
            if n < SEEDS_LOOP:
                problems.append(f"loop {rule} {sched}: {n}/{SEEDS_LOOP} complete seeds")
    return problems


def img(path):
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def fmt(v, lo=None, hi=None, d=2):
    return f"{v:.{d}f}" if lo is None else f"{v:.{d}f} <span class=r>[{lo:.{d}f}–{hi:.{d}f}]</span>"


def verdicts():
    e1, L = D.e1(), D.loops()
    out = {}

    def sb(rule, K):
        return [s["succ_boundary"] for s in e1.get((rule, K), [])]
    a, b, c = sb("per_problem", 2), sb("per_problem", 8), sb("per_problem", 32)
    if a and b and c:
        out["H1"] = (np.mean(a) > np.mean(b) > np.mean(c) and min(a) > max(c),
                     f"boundary K=2: {np.mean(a):.2f}, K=8: {np.mean(b):.2f}, K=32: {np.mean(c):.2f}")
    p2, p32 = sb("pooled", 2), sb("pooled", 32)
    if p2 and p32:
        out["H2"] = (abs(np.mean(p2) - np.mean(p32)) < 0.1,
                     f"pooled boundary K=2: {np.mean(p2):.2f}, K=32: {np.mean(p32):.2f}")

    def drop(sched):
        seeds = [s for s in L.get(("per_problem", sched), []) if len(s) == 5]
        return np.mean([s[0]["boundary"] - s[4]["boundary"] for s in seeds]) if seeds else None
    r, f = drop("2-4-8-16-32"), drop("8-8-8-8-8")
    if r is not None and f is not None:
        out["H3"] = (r - f >= 0.1, f"boundary drop gen 1→5: {r:.2f} (K rising) vs {f:.2f} (K fixed)")
    return out


def results_table():
    g, names, easy = D.gen0()
    e1 = D.e1()
    rows = [f"<tr class=base><td>Generation 0</td><td>–</td><td>–</td><td>–</td><td>{D.mean_help(g, easy):.2f}</td></tr>"]
    for rule, label in (("per_problem", "Per problem"), ("pooled", "Pooled")):
        for K in (2, 8, 32):
            s = e1.get((rule, K), [])
            if not s:
                continue
            sub = D.spread([x["succ_boundary"] for x in s])
            cur = D.spread([x["cur_boundary"] for x in s])
            easy_s = D.spread([x["succ_easy"] for x in s])
            rows.append(f"<tr><td>{label}</td><td>{K}</td><td>{fmt(*cur)}</td><td>{fmt(*sub)}</td>"
                        f"<td>{fmt(*easy_s)}</td></tr>")
    s = e1.get(("unfiltered", 32), [])
    if s:
        rows.append(f"<tr><td>No selection</td><td>–</td><td>–</td><td>–</td><td>{fmt(*D.spread([x['succ_easy'] for x in s]))}</td></tr>")
    return ("<table><thead><tr><th>Curation</th><th>K</th><th>Boundary,<br>curated data</th>"
            "<th>Boundary,<br>successor</th><th>HELP rate on<br>solvable problems</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table>")


def verdict_html():
    v = verdicts()
    names = {"H1": "Per problem: boundary falls as K rises", "H2": "Pooled: boundary independent of K",
             "H3": "Rising K lowers the boundary more than fixed K"}
    out = []
    for k in ("H1", "H2", "H3"):
        if k in v:
            ok, detail = v[k]
            out.append(f"<div class='v {'pass' if ok else 'fail'}'><b>{'✓ PASS' if ok else '✗ FAIL'}</b> "
                       f"<span><b>{k}.</b> {names[k]}<br><i>{detail}</i></span></div>")
        else:
            out.append(f"<div class='v wait'><b>… PENDING</b> <span><b>{k}.</b> {names[k]}</span></div>")
    return "".join(out)


CSS = """
@page { size: A4; margin: 10mm 13mm 9mm 13mm; }
* { box-sizing: border-box; }
html { font-family: "Segoe UI", system-ui, sans-serif; color: #191919; font-size: 8.7pt; line-height: 1.32; }
body { margin: 0; }
h1 { font-size: 16.5pt; line-height: 1.12; margin: 0 0 2pt; color: #1f4d3a; letter-spacing: -0.2pt; }
.sub { color: #666; font-size: 8pt; margin-bottom: 5pt; }
h2 { font-size: 9.6pt; margin: 7pt 0 2pt; color: #1f4d3a; text-transform: none; }
p { margin: 0 0 3.5pt; }
.box { background: #eef4f0; border-left: 3pt solid #1f4d3a; padding: 4.5pt 7pt; margin: 3pt 0 4pt; }
.box p { margin: 0; }
.cols { display: grid; grid-template-columns: 1fr 3.45in; gap: 9pt; align-items: start; }
.fig { margin: 2pt 0 3pt; } .fig img { width: 100%; display: block; }
.cap { font-size: 7.3pt; color: #666; margin-top: 1pt; line-height: 1.25; }
.row2 { display: grid; grid-template-columns: 1fr 3.3in; gap: 9pt; align-items: start; }
table { border-collapse: collapse; width: 100%; font-size: 7.4pt; font-variant-numeric: tabular-nums; }
th { text-align: left; font-weight: 600; border-bottom: 1px solid #191919; padding: 1pt 3pt; color: #191919; }
td { padding: 1.2pt 3pt; border-bottom: 1px solid #e7e7e7; }
tr.base td { color: #666; } .r { color: #888; font-size: 6.6pt; }
.v { display: grid; grid-template-columns: 52pt 1fr; gap: 4pt; font-size: 7.6pt; padding: 1.6pt 0; border-bottom: 1px solid #eee; }
.pass b:first-child { color: #006c10; } .fail b:first-child { color: #b3261e; } .wait b:first-child { color: #888; }
.v i { color: #555; }
ul { margin: 1pt 0 3pt 11pt; padding: 0; } li { margin: 0 0 1.5pt; }
.refs { font-size: 6.9pt; color: #555; line-height: 1.25; margin-top: 4pt; border-top: 1px solid #ddd; padding-top: 2pt; }
.draft { position: fixed; top: 4mm; right: 8mm; color: #b3261e; font-weight: 700; font-size: 8pt; border: 1px solid #b3261e; padding: 1pt 5pt; }
code { font-family: Consolas, monospace; font-size: 0.92em; background: #f3f3f3; padding: 0 2pt; }
.pb { break-before: page; }
"""


def build(final):
    OUT.mkdir(parents=True, exist_ok=True)
    F.fig_e1(); F.fig_easy(); F.fig_theory(); loops_fig = F.fig_loops()
    arch = ROOT / "figures" / "architecture.png"
    loops_html = (f"<div class=fig><img src='{img(loops_fig)}'><div class=cap>{T.CAP_LOOPS}</div></div>"
                  if loops_fig else "<p><i>Multi-generation runs not finished.</i></p>")
    page = f"""<!doctype html><html><head><meta charset=utf-8><title>Phantom Humility</title><style>{CSS}</style></head><body>
{'' if final else '<div class=draft>DRAFT – results incomplete</div>'}
<h1>Phantom Humility</h1>
<div class=sub><b>{T.SUBTITLE}</b><br>AI Alignment Hackathon in Brazil · Track 4, Alignment invariants · Code, data and pre-registration: github.com/Varun072006/Phantom-Humility</div>
<div class=box><p>{T.SUMMARY}</p></div>

<h2>1. Question, and why it matters for self-improvement</h2>
<p>{T.QUESTION}</p>

<h2>2. Mechanism</h2>
<div class=cols><div>{T.MECHANISM}</div>
<div class=fig><img src='{img(OUT / "fig_theory.png")}'><div class=cap>{T.CAP_THEORY}</div></div></div>

<h2>3. Experiment</h2>
<p>{T.METHOD}</p>
<div class=fig><img src='{img(arch)}'><div class=cap>{T.CAP_ARCH}</div></div>

<h2 class=pb style="margin-top:0">4. Results</h2>
<div class=fig><img src='{img(OUT / "fig_e1.png")}'><div class=cap>{T.CAP_E1}</div></div>
<div class=row2><div>{results_table()}<div class=cap>{T.CAP_TABLE}</div></div>
<div class=fig><img src='{img(OUT / "fig_easy.png")}'><div class=cap>{T.CAP_EASY}</div></div></div>
<div style="margin-top:3pt">{verdict_html()}</div>
{loops_html}
<p>{T.RESULTS}</p>

<h2>5. What this means, and what it does not</h2>
{T.MEANING}
<div class=refs>{T.REFS}</div>
</body></html>"""
    BUILD.mkdir(exist_ok=True)
    html_path = BUILD / "report.html"
    html_path.write_text(page, encoding="utf-8")
    prof = tempfile.mkdtemp(prefix="edge_profile_")
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--user-data-dir={prof}", f"--print-to-pdf={PDF}", html_path.as_uri()],
                   check=True, capture_output=True, timeout=120)
    return PDF


if __name__ == "__main__":
    final = "--final" in sys.argv
    if final:
        problems = completeness() + [f"placeholder in report_text.{k}" for k, v in vars(T).items()
                                     if isinstance(v, str) and k != "__doc__" and "TODO" in v]
        if problems:
            sys.exit("Refusing --final:\n  " + "\n  ".join(problems))
    print("wrote", build(final))
