"""
Chart primitives for the static report (no JavaScript, no external libraries).

Charts are HTML grids with inline SVG tracks: geometry (gridlines, intervals,
bands) is SVG stretched to the track, while every piece of text and every
round marker is HTML positioned in percent. Text therefore never scales with
the chart width, and markers stay round at any size.

Every label is escaped; missing / infinite values are shown as "n/a" rather
than breaking the chart. Colours come from CSS custom properties defined in
the template, so charts follow the page's light / dark theme.
"""
from __future__ import annotations

import math
from html import escape
from typing import Any, Dict, List, Optional, Sequence, Tuple

_SVG_OPEN = '<svg viewBox="0 0 1000 10" preserveAspectRatio="none" aria-hidden="true">'


def _finite(x) -> bool:
    return x is not None and not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x)


def fmt(x: Optional[float]) -> str:
    """Compact number for chart labels (typographic minus)."""
    if not _finite(x):
        return "n/a"
    ax = abs(x)
    if ax != 0 and (ax < 1e-3 or ax >= 1e6):
        s = f"{x:.2e}"
    elif ax >= 1000:
        s = f"{x:,.0f}"
    elif ax >= 100:
        s = f"{x:.1f}"
    elif ax >= 10:
        s = f"{x:.2f}"
    else:
        s = f"{x:.4f}".rstrip("0").rstrip(".")
    if s in ("-0", ""):
        s = "0"
    return s.replace("-", "−", 1) if s.startswith("-") else s


def nice_ticks(lo: float, hi: float, n: int = 5) -> Tuple[float, float, List[float]]:
    """A rounded domain covering [lo, hi] and ~n evenly spaced tick values inside it."""
    if not (_finite(lo) and _finite(hi)):
        return 0.0, 1.0, [0.0, 1.0]
    if hi < lo:
        lo, hi = hi, lo
    if hi == lo:
        pad = abs(lo) * 0.1 or 1.0
        lo, hi = lo - pad, hi + pad
    raw = (hi - lo) / max(n, 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = mag
    for m in (1, 2, 2.5, 5, 10):
        step = m * mag
        if (hi - lo) / step <= n:
            break
    d0 = math.floor(lo / step + 1e-9) * step
    d1 = math.ceil(hi / step - 1e-9) * step
    ticks, t, i = [], d0, 0
    while t <= d1 + step * 1e-6 and i < 50:
        ticks.append(round(t, 12))
        i += 1
        t = d0 + i * step
    return d0, d1, ticks


class _Scale:
    def __init__(self, lo: float, hi: float):
        self.lo, self.hi = lo, hi
        self.span = (hi - lo) or 1.0

    def pct(self, v: float) -> float:
        return max(0.0, min(100.0, (v - self.lo) / self.span * 100.0))

    def u(self, v: float) -> float:                  # svg units (0..1000)
        return self.pct(v) * 10.0


def _domain(values: Sequence[float], include: Sequence[float] = ()) -> Tuple[float, float, List[float]]:
    vals = [v for v in list(values) + list(include) if _finite(v)]
    if not vals:
        return nice_ticks(0.0, 1.0)
    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * 0.04
    return nice_ticks(lo - pad, hi + pad)


def tick_fmt(t: float, step: float) -> str:
    """Tick label with just enough decimals for the step size."""
    if not _finite(t):
        return ""
    big = max(abs(t), abs(step))
    if big >= 1e6 or (step and abs(step) < 1e-4):
        s = f"{t:.1e}".replace("e+0", "e").replace("e-0", "e-").replace("e+", "e")
    else:
        dec = max(0, -math.floor(math.log10(abs(step)))) if step else 0
        if step and abs(step * 10 ** dec - round(step * 10 ** dec)) > 1e-9:
            dec += 1
        s = f"{t:,.{dec}f}"
    if s.lstrip("-").strip("0.,") == "":
        s = "0"
    return s.replace("-", "−", 1) if s.startswith("-") else s


def _axis(sc: _Scale, ticks: Sequence[float], legend: str = "") -> str:
    step = (ticks[1] - ticks[0]) if len(ticks) > 1 else 0.0
    # thin the labels when there are many (gridlines stay)
    every = 2 if len(ticks) > 7 else 1
    spans = "".join(f'<span style="left:{sc.pct(t):.2f}%">{tick_fmt(t, step)}</span>'
                    for i, t in enumerate(ticks) if i % every == 0)
    leg = f'<div class="fp-legend">{escape(legend)}</div>' if legend else ""
    return f'<div class="fp-axis"><div></div><div class="fp-ticks">{spans}</div><div></div></div>{leg}'


def _grid_lines(sc: _Scale, ticks: Sequence[float]) -> str:
    return "".join(f'<line class="g" x1="{sc.u(t):.1f}" y1="0" x2="{sc.u(t):.1f}" y2="10" '
                   f'vector-effect="non-scaling-stroke"/>' for t in ticks)


def forest(rows: Sequence[Dict[str, Any]], *, title: str = "", direction: str = "",
           reference: Optional[float] = None, rope: Optional[float] = None,
           include: Sequence[float] = (), legend: str = "") -> str:
    """
    Point estimates with 95% interval bars, one row per item; individual
    fold / seed scores (``points``) are drawn as faint ticks behind the bar.

    Row keys: ``label``, ``sub`` (small second line), ``mean``, ``lo``, ``hi``,
    ``points`` (list), ``tone`` ("hi" | "pos" | "neg" | "eq" | "ref" | ""),
    ``rope`` (per-row band around ``reference``), ``value`` (right-hand text
    override), ``note`` (small text under the value).

    ``reference`` draws a dashed line (e.g. 0 for paired differences);
    ``rope`` shades +-rope around it so "practically equivalent" is visible.
    """
    if not rows:
        return ""
    vals: List[float] = []
    for r in rows:
        vals += [r.get(k) for k in ("mean", "lo", "hi")]
        vals += list(r.get("points") or [])
    inc = list(include)
    if _finite(reference):
        inc.append(reference)
        for rp in [rope] + [r.get("rope") for r in rows]:
            if _finite(rp):
                inc += [reference - rp, reference + rp]
    d0, d1, ticks = _domain(vals, inc)
    sc = _Scale(d0, d1)
    out = [f'<div class="forest" role="figure" aria-label="{escape(title or "interval plot")}">']
    if title or direction:
        out.append(f'<div class="fp-head"><span class="eyebrow">{escape(title)}</span>'
                   f'<span class="eyebrow">{direction}</span></div>')
    for r in rows:
        tone = r.get("tone") or ""
        cls = "fp-row" + (" hi" if tone == "hi" else f" t-{tone}" if tone else "")
        m, lo, hi = r.get("mean"), r.get("lo"), r.get("hi")
        svg = [_SVG_OPEN, _grid_lines(sc, ticks)]
        rp = r.get("rope", rope)
        if _finite(reference) and _finite(rp) and rp > 0:
            xa, xb = sc.u(reference - rp), sc.u(reference + rp)
            svg.append(f'<rect class="rope" x="{xa:.1f}" y="0" width="{max(xb - xa, 1):.1f}" height="10"/>')
        if _finite(reference):
            xr = sc.u(reference)
            svg.append(f'<line class="z" x1="{xr:.1f}" y1="0" x2="{xr:.1f}" y2="10" vector-effect="non-scaling-stroke"/>')
        for p in r.get("points") or []:
            if _finite(p):
                xp = sc.u(p)
                svg.append(f'<line class="g" x1="{xp:.1f}" y1="2.6" x2="{xp:.1f}" y2="7.4" '
                           f'style="stroke:var(--faint);opacity:.7" vector-effect="non-scaling-stroke"/>')
        if _finite(lo) and _finite(hi):
            a, b = sc.u(lo), sc.u(hi)
            svg.append(f'<line class="ci" x1="{a:.1f}" y1="5" x2="{b:.1f}" y2="5" vector-effect="non-scaling-stroke"/>')
            for x in (a, b):
                svg.append(f'<line class="cap" x1="{x:.1f}" y1="3.2" x2="{x:.1f}" y2="6.8" vector-effect="non-scaling-stroke"/>')
        svg.append("</svg>")
        dot = f'<span class="fp-dot" style="left:{sc.pct(m):.2f}%"></span>' if _finite(m) else ""
        if tone == "ref" and _finite(m):
            dot = (f'<span class="fp-dot" style="left:{sc.pct(m):.2f}%;background:var(--surface);'
                   f'border-color:var(--faint);border-style:dashed"></span>')
        sub = f"<small>{escape(str(r['sub']))}</small>" if r.get("sub") else ""
        val = r.get("value")
        if val is None:
            val = fmt(m)
            note = f"[{fmt(lo)}, {fmt(hi)}]" if _finite(lo) and _finite(hi) else ""
        else:
            note = ""
        note = r.get("note", note)
        note_html = f"<small>{escape(note)}</small>" if note else ""
        out.append(f'<div class="{cls}"><div class="fp-label"><b>{escape(str(r.get("label", "")))}</b>{sub}</div>'
                   f'<div class="fp-track">{"".join(svg)}{dot}</div>'
                   f'<div class="fp-val">{escape(val)}{note_html}</div></div>')
    out.append(_axis(sc, ticks, legend))
    out.append("</div>")
    return "".join(out)


def bars(rows: Sequence[Dict[str, Any]], *, title: str = "", direction: str = "",
         threshold: Optional[float] = None, threshold_label: str = "", value_max: Optional[float] = None,
         legend: str = "") -> str:
    """
    Horizontal bars from zero (e.g. per-column predictiveness), with an
    optional dashed threshold (e.g. the full model's skill). Row keys:
    ``label``, ``sub``, ``value``, ``tone`` ("neg" | "pos" | "hi" | ""), ``note``.
    """
    if not rows:
        return ""
    vals = [r.get("value") for r in rows if _finite(r.get("value"))]
    inc = [0.0] + ([threshold] if _finite(threshold) else []) + ([value_max] if _finite(value_max) else [])
    lo, hi = min(vals + inc), max(vals + inc)
    d0, d1, ticks = nice_ticks(lo, hi)
    if _finite(value_max):
        d1 = value_max
        ticks = [t for t in ticks if t <= value_max + 1e-12]
    sc = _Scale(d0, d1)
    out = [f'<div class="forest bars" role="figure" aria-label="{escape(title or "bar chart")}">']
    if title or direction:
        out.append(f'<div class="fp-head"><span class="eyebrow">{escape(title)}</span>'
                   f'<span class="eyebrow">{direction}</span></div>')
    for r in rows:
        v = r.get("value")
        tone = r.get("tone") or ""
        colour = {"neg": "var(--neg)", "pos": "var(--pos)", "hi": "var(--accent)", "warn": "var(--warn)"}.get(tone, "var(--ink-2)")
        svg = [_SVG_OPEN, _grid_lines(sc, ticks)]
        if _finite(v):
            a, b = sorted((sc.u(0.0), sc.u(v)))
            svg.append(f'<rect x="{a:.1f}" y="2.2" width="{max(b - a, 2):.1f}" height="5.6" style="fill:{colour}"/>')
        if _finite(threshold):
            xt = sc.u(threshold)
            svg.append(f'<line class="z" x1="{xt:.1f}" y1="0" x2="{xt:.1f}" y2="10" vector-effect="non-scaling-stroke"/>')
        svg.append("</svg>")
        sub = f"<small>{escape(str(r['sub']))}</small>" if r.get("sub") else ""
        note = f"<small>{escape(r['note'])}</small>" if r.get("note") else ""
        out.append(f'<div class="fp-row"><div class="fp-label"><b>{escape(str(r.get("label", "")))}</b>{sub}</div>'
                   f'<div class="fp-track">{"".join(svg)}</div><div class="fp-val">{fmt(v)}{note}</div></div>')
    out.append(_axis(sc, ticks, legend or (f"- - {threshold_label}" if threshold_label and _finite(threshold) else "")))
    out.append("</div>")
    return "".join(out)


def share_bar(parts: Sequence[Tuple[str, float]], *, title: str = "") -> str:
    """One stacked 100% bar (e.g. class balance) with a legend of counts and shares."""
    parts = [(str(k), float(v)) for k, v in parts if _finite(v) and v >= 0]
    total = sum(v for _, v in parts)
    if not parts or total <= 0:
        return ""
    shades = ["var(--ink)", "var(--accent)", "var(--warn)", "var(--adv)", "var(--neg)", "var(--faint)"]
    segs, legend, x = [], [], 0.0
    for i, (k, v) in enumerate(parts[:24]):
        w = v / total * 1000
        c = shades[i % len(shades)]
        segs.append(f'<rect x="{x:.2f}" y="0" width="{max(w - 3, 0.5):.2f}" height="10" style="fill:{c}"/>')
        legend.append(f'<span><i style="background:{c}"></i>{escape(k)} <b>{v:,.0f}</b> '
                      f'<em>{v / total:.1%}</em></span>')
        x += w
    head = f'<div class="fp-head"><span class="eyebrow">{escape(title)}</span></div>' if title else ""
    return (f'<div class="share" role="figure" aria-label="{escape(title or "shares")}">{head}'
            f'<div class="share-bar"><svg viewBox="0 0 1000 10" preserveAspectRatio="none" aria-hidden="true">'
            f'{"".join(segs)}</svg></div><div class="share-legend">{"".join(legend)}</div></div>')


def mini_bar(frac: Optional[float], tone: str = "") -> str:
    """Inline 0..1 bar for table cells (e.g. missing fraction)."""
    if not _finite(frac):
        return ""
    w = max(0.0, min(1.0, frac)) * 100
    c = {"neg": "var(--neg)", "warn": "var(--warn)"}.get(tone, "var(--ink-2)")
    return f'<span class="mini"><i style="width:{w:.1f}%;background:{c}"></i></span>'


def line_chart(series: Sequence[Tuple[str, Sequence[float], Sequence[float]]], *,
               title: str = "", x_label: str = "", y_label: str = "") -> str:
    """Multi-series line chart (e.g. learning curves); series = (name, xs, ys).
    Lines are SVG; axis labels and series names are HTML so they never scale."""
    pts = [(x, y) for _, xs, ys in series for x, y in zip(xs, ys) if _finite(x) and _finite(y)]
    if not pts:
        return ""
    x0, x1, xt = nice_ticks(min(p[0] for p in pts), max(p[0] for p in pts))
    y0, y1, yt = nice_ticks(min(p[1] for p in pts), max(p[1] for p in pts), 4)
    sx, sy = _Scale(x0, x1), _Scale(y0, y1)
    colours = ["var(--ink)", "var(--accent)", "var(--warn)", "var(--adv)", "var(--neg)", "var(--faint)"]
    svg = ['<svg viewBox="0 0 1000 400" preserveAspectRatio="none" aria-hidden="true">']
    for t in yt:
        y = 400 - sy.pct(t) * 4
        svg.append(f'<line class="g" x1="0" y1="{y:.1f}" x2="1000" y2="{y:.1f}" vector-effect="non-scaling-stroke"/>')
    legend = []
    for i, (name, xs, ys) in enumerate(series):
        p = [(sx.u(x), 400 - sy.pct(y) * 4) for x, y in zip(xs, ys) if _finite(x) and _finite(y)]
        if not p:
            continue
        c = colours[i % len(colours)]
        svg.append(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in p)}" '
                   f'style="fill:none;stroke:{c};stroke-width:2" vector-effect="non-scaling-stroke"/>')
        legend.append(f'<span><i style="background:{c}"></i>{escape(str(name))}</span>')
    svg.append("</svg>")
    yl = "".join(f'<span style="bottom:{sy.pct(t):.2f}%">{fmt(t)}</span>' for t in yt)
    xl = "".join(f'<span style="left:{sx.pct(t):.2f}%">{fmt(t)}</span>' for t in xt)
    head = (f'<div class="fp-head"><span class="eyebrow">{escape(title)}</span>'
            f'<span class="eyebrow">{escape(y_label)}</span></div>') if title or y_label else ""
    return (f'<div class="lc" role="figure" aria-label="{escape(title or "line chart")}">{head}'
            f'<div class="lc-plot"><div class="lc-y">{yl}</div><div class="lc-area">{"".join(svg)}</div></div>'
            f'<div class="lc-x"><div class="fp-ticks">{xl}</div></div>'
            f'<div class="share-legend">{"".join(legend)}'
            f'{"<span class=lc-xl>" + escape(x_label) + "</span>" if x_label else ""}</div></div>')
