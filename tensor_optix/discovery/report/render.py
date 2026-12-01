"""
Render a discovery report dict to static HTML (and to plain text).

The renderer is a pure function of ``DiscoveryReport.to_dict()``: it never
sees live objects, so the HTML can only show what the report actually
contains, and the embedded JSON makes the page round-trip exactly.

Every value that came from the user's data (column names, category values,
finding ids, notes) is passed through ``html.escape``.
"""
from __future__ import annotations

import json
import math
from datetime import datetime
from html import escape
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import svg
from .io import embed_json
from .template import CSS, PAGE

_SEV_ORDER = {"critical": 3, "warning": 2, "advisory": 1, "info": 0}
_SEVERITIES = ("critical", "warning", "advisory", "info")
_VERDICT_TEXT = {
    "clear_winner": "Clear winner",
    "tie_simplest_chosen": "Tie — simplest family chosen",
    "undetermined": "Too close to call",
    "abstain": "No learnable signal found",
}
_CMP_TONE = {"better": "pos", "worse": "neg", "equivalent": "eq"}
_MAX_TABLE_ROWS = 200
_DASH = '<span class="dash">—</span>'


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def e(x: Any) -> str:
    return escape("" if x is None else str(x), quote=True)


def _isnum(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def num(x: Any, digits: int = 4) -> str:
    """Plain-text number (used by the text summary and inside HTML)."""
    if x is None or isinstance(x, bool) or not isinstance(x, (int, float)):
        return "n/a" if x is None else e(x)
    if isinstance(x, float) and not math.isfinite(x):
        return "n/a"
    if isinstance(x, int):
        return f"{x:,}"
    ax = abs(x)
    if ax != 0 and (ax < 1e-3 or ax >= 1e6):
        return f"{x:.3g}"
    return f"{x:.{digits}f}".rstrip("0").rstrip(".") if ax < 1000 else f"{x:,.1f}"


def hnum(x: Any, digits: int = 4) -> str:
    """Number for display in HTML: typographic minus, em dash for missing."""
    if x is None:
        return _DASH
    s = num(x, digits)
    return "−" + s[1:] if s.startswith("-") else s


def signed(x: Any) -> str:
    if not _isnum(x) or not math.isfinite(x):
        return "n/a"
    return ("+" if x > 0 else "") + svg.fmt(x)


def interval(iv: Optional[List[float]]) -> str:
    if not iv or len(iv) != 2:
        return "n/a"
    return f"[{num(iv[0])}, {num(iv[1])}]"


def hinterval(iv: Optional[List[float]]) -> str:
    if not iv or len(iv) != 2:
        return _DASH
    return f"[{hnum(iv[0])}, {hnum(iv[1])}]"


def _human(k: Any) -> str:
    return str(k).replace("_", " ")


def _duration(s: Any) -> str:
    if not _isnum(s) or not math.isfinite(s):
        return "—"
    if s < 60:
        return f"{s:.1f}s"
    m, sec = divmod(int(round(s)), 60)
    if m < 60:
        return f"{m}m {sec:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m"


def _date(iso: Any) -> str:
    try:
        dt = datetime.fromisoformat(str(iso))
        tz = dt.strftime("%Z") or ""
        return dt.strftime("%d %b %Y, %H:%M") + (f" {tz}" if tz else "")
    except (TypeError, ValueError):
        return e(iso)


def _code(text: str) -> str:
    """Escaped code with comments dimmed."""
    out = []
    for line in str(text).split("\n"):
        i = line.find("#")
        if i >= 0:
            out.append(e(line[:i]) + f'<span class="c">{e(line[i:])}</span>')
        else:
            out.append(e(line))
    return "<pre>" + "\n".join(out) + "</pre>"


# ---------------------------------------------------------------------------
# Generic value / spec / table rendering
# ---------------------------------------------------------------------------

def _value(v: Any, depth: int = 0) -> str:
    if v is None or (isinstance(v, str) and not v.strip()):
        return _DASH
    if isinstance(v, bool):
        return "yes" if v else "no"
    if _isnum(v):
        return hnum(v)
    if isinstance(v, str):
        return f'<span class="txt">{e(v)}</span>' if (" " in v or len(v) > 32) else e(v)
    if isinstance(v, dict):
        if not v:
            return _DASH
        if depth >= 2:
            return f'<span class="txt">{e(json.dumps(v, default=str)[:300])}</span>'
        cells = "".join(f"<span>{e(_human(k))}</span><span>{_value(x, depth + 1)}</span>" for k, x in v.items())
        return f'<div class="nest">{cells}</div>'
    if isinstance(v, (list, tuple)):
        if not v:
            return _DASH
        if all(isinstance(x, dict) for x in v):
            return _table(list(v)) if depth == 0 else f"{len(v)} item(s)"
        if all(not isinstance(x, (dict, list, tuple)) for x in v):
            nums = [x for x in v if _isnum(x) and math.isfinite(x)]
            if len(nums) == len(v) and len(v) > 8:
                body = ", ".join(hnum(x) for x in v[:400])
                return (f'<span class="range">{len(v)} values <small>min</small> {hnum(min(nums))} '
                        f'<small>median</small> {hnum(sorted(nums)[len(nums) // 2])} <small>max</small> '
                        f'{hnum(max(nums))}</span><details><summary>all values</summary>'
                        f'<div class="dbody txt">{body}</div></details>')
            chips = "".join(f"<span>{_value(x, depth + 1)}</span>" for x in v[:24])
            more = f"<span>+{len(v) - 24}</span>" if len(v) > 24 else ""
            return f'<div class="vals">{chips}{more}</div>'
        return f"{len(v)} item(s)"
    return e(v)


def _is_wide(v: Any) -> bool:
    if isinstance(v, dict):
        return bool(v)
    if isinstance(v, (list, tuple)):
        return len(v) > 4 or any(isinstance(x, (dict, list, tuple)) for x in v)
    return isinstance(v, str) and len(v) > 48


def _spec(d: Dict[str, Any], skip: Sequence[str] = ()) -> str:
    items = [(k, v) for k, v in (d or {}).items() if k not in skip]
    if not items:
        return '<p class="empty">none</p>'
    # narrow items first so the grid packs; wide ones span the full row after them
    items.sort(key=lambda kv: _is_wide(kv[1]))
    cells = []
    for k, v in items:
        cls = ' class="wide"' if _is_wide(v) else ""
        cells.append(f"<div{cls}><dt>{e(_human(k))}</dt><dd>{_value(v)}</dd></div>")
    return f'<dl class="spec">{"".join(cells)}</dl>'


def _table(rows: List[Dict[str, Any]], columns: Optional[List[str]] = None,
           raw: Sequence[str] = (), num_cols: Sequence[str] = ()) -> str:
    """Generic table. Columns in ``raw`` hold pre-rendered HTML."""
    if not rows:
        return '<p class="empty">none</p>'
    if columns is None:
        columns = []
        for r in rows:
            for k in r:
                if k not in columns:
                    columns.append(k)
    numeric = set(num_cols)
    for c in columns:
        vals = [r.get(c) for r in rows if r.get(c) is not None]
        if vals and all(_isnum(v) for v in vals):
            numeric.add(c)
    head = "".join(f'<th{" class=num" if c in numeric else ""}>{e(_human(c))}</th>' for c in columns)
    body = []
    for r in rows[:_MAX_TABLE_ROWS]:
        cells = []
        for c in columns:
            v = r.get(c)
            html = (v if v is not None else _DASH) if c in raw else _value(v, depth=1)
            cells.append(f'<td{" class=num" if c in numeric else ""}>{html}</td>')
        trc = f' class="{e(r["_cls"])}"' if r.get("_cls") else ""
        body.append(f"<tr{trc}>{''.join(cells)}</tr>")
    more = ""
    if len(rows) > _MAX_TABLE_ROWS:
        more = f'<p class="more">… {len(rows) - _MAX_TABLE_ROWS} more row(s) in the embedded JSON.</p>'
    return (f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>{more}')


def _block(title: str, content: str, note: str = "") -> str:
    n = f"<p>{note}</p>" if note else ""
    return f'<div class="block"><header><h3>{e(title)}</h3>{n}</header><div>{content}</div></div>'


def _section(sid: str, n: int, title: str, body: str, lede: str = "") -> str:
    ld = f'<p class="lede">{lede}</p>' if lede else ""
    return f'<section id="{sid}"><h2><span class="sn">{n:02d}</span>{e(title)}</h2>{ld}{body}</section>'


# ---------------------------------------------------------------------------
# Report helpers
# ---------------------------------------------------------------------------

def _sorted_findings(d: Dict[str, Any]) -> List[Dict[str, Any]]:
    return sorted(d.get("findings") or [], key=lambda f: (-_SEV_ORDER.get(f["severity"], 0), f["id"]))


def _decision(d: Dict[str, Any], fid: str) -> Dict[str, Any]:
    return (d.get("decisions") or {}).get(fid) or {"state": "pending"}


def _split_key(key: str) -> Tuple[str, str, str]:
    parts = str(key).split(":", 2)
    if len(parts) == 3:
        return parts[0], parts[1], parts[2]
    if len(parts) == 2:
        return "", parts[0], parts[1]
    return "", str(key), ""


def _key_label(key: str) -> str:
    """Family name from an experiment key ``stage:family:config`` (any other string as is)."""
    parts = str(key).split(":", 2)
    return parts[1] if len(parts) >= 2 else str(key)


def _cfg_text(cfg: Dict[str, Any], family: str = "") -> str:
    if not cfg:
        return ""
    if cfg.get("name"):
        return str(cfg["name"])
    bits = []
    for k, v in cfg.items():
        if isinstance(v, (dict, list)) and not v:
            continue
        if k == "algorithm" and str(v) == family:
            continue
        if isinstance(v, bool):
            v = "on" if v else "off"
        elif isinstance(v, list):
            v = "x".join(str(x) for x in v)
        bits.append(f"{k}={v}")
    return "  ".join(bits)


def _key_sub(key: str) -> str:
    stage, fam, cfg = _split_key(key)
    try:
        c = json.loads(cfg) if cfg else {}
        txt = _cfg_text(c, fam) if isinstance(c, dict) else str(cfg)
    except (TypeError, ValueError):
        txt = cfg
    return " · ".join(x for x in (stage, txt) if x)


def _family_label(exp: Dict[str, Any]) -> str:
    tag = _cfg_text(exp.get("config") or {}, exp.get("family", ""))
    return f"{exp['family']} ({tag})" if tag else exp["family"]


def _is_recommended(x: Dict[str, Any], rec: Dict[str, Any]) -> bool:
    if not rec.get("family") or x.get("family") != rec["family"]:
        return False
    rc = rec.get("config") or {}
    return not rc or (x.get("config") or {}) == rc


def _finite_list(xs: Any) -> List[float]:
    return [x for x in (xs or []) if _isnum(x) and math.isfinite(x)]


# ---------------------------------------------------------------------------
# Masthead, navigation, summary
# ---------------------------------------------------------------------------

def _masthead(d: Dict[str, Any]) -> str:
    domain = {"ml": "Dataset", "rl": "Environment"}.get(d.get("domain"), _human(d.get("domain") or "—"))
    meta = [("Subject", e(domain)), ("Created", _date(d.get("created_at"))),
            ("tensor-optix", e(d.get("tensor_optix_version") or "—")),
            ("Schema · seed", f"v{e(d.get('schema_version'))} · {e(d.get('seed'))}")]
    cells = "".join(f"<div><span>{k}</span><b>{v}</b></div>" for k, v in meta)
    return (f'<header class="masthead"><div><div class="brand"><b>tensor-optix</b> / discovery</div>'
            f'<h1>Discovery report</h1></div><div class="meta">{cells}</div></header>')


def _nav(items: List[Tuple[str, str]]) -> str:
    links = "".join(f'<li><a href="#{sid}">{e(t)}</a></li>' for sid, t in items)
    return f'<nav class="toc" aria-label="Sections"><ol>{links}</ol></nav>'


def _summary(d: Dict[str, Any]) -> str:
    rec = d.get("recommendation") or {}
    verdict = rec.get("verdict", "undetermined")
    fam = rec.get("family")
    if fam:
        name = f'<div class="hero-name">{e(fam)}</div>'
    else:
        name = ('<div class="hero-name none">'
                + ("No family recommended" if verdict == "abstain" else "No single family recommended") + "</div>")
    cfg = _cfg_text(rec.get("config") or {}, fam or "")
    cfg_html = f'<p class="side-note mono">{e(cfg)}</p>' if cfg else ""
    score = ""
    if rec.get("expected_score") is not None:
        score = (f'<div class="score"><div><div class="eyebrow">Expected {e(rec.get("metric") or "score")}</div>'
                 f'<div class="big">{hnum(rec["expected_score"])}</div></div>'
                 f'<div class="ci">95% CI {hinterval(rec.get("expected_interval"))}</div></div>')
    reasons = "".join(f"<li>{e(r)}</li>" for r in (rec.get("rationale") or [])[:3])
    reasons = f'<ul class="reasons">{reasons}</ul>' if reasons else ""
    alts = rec.get("alternatives") or []
    alt_line = f'<p class="alts">Still in contention: <b>{e(", ".join(alts))}</b></p>' if alts else ""

    counts = {s: 0 for s in _SEVERITIES}
    for f in d.get("findings") or []:
        counts[f["severity"]] = counts.get(f["severity"], 0) + 1
    tally = "".join(
        f'<div class="sev-{s}{" zero" if not counts.get(s) else ""}"><span><i class="sq"></i>{s}</span>'
        f'<b>{counts.get(s, 0)}</b></div>' for s in _SEVERITIES)
    risks = [f for f in _sorted_findings(d) if _SEV_ORDER.get(f["severity"], 0) >= 1][:3]
    if risks:
        risk_html = '<ul class="risk-list">' + "".join(
            f'<li class="sev-{e(f["severity"])}"><i class="sq" style="margin-top:6px"></i>'
            f'<span>{e(f["statement"])}</span></li>' for f in risks) + "</ul>"
    else:
        risk_html = '<p class="side-note">Nothing above info level. Review the findings before training anyway.</p>'

    hero = (
        '<section id="summary" class="hero">'
        f'<div class="hero-main"><div class="eyebrow">Recommended family</div>{name}'
        f'<span class="verdict v-{e(verdict)}"><i></i>{e(_VERDICT_TEXT.get(verdict, verdict))}</span>'
        f'{cfg_html}{score}{reasons}{alt_line}</div>'
        f'<aside class="hero-side"><div class="eyebrow">Findings</div><div class="tally">{tally}</div>'
        f'<div class="eyebrow" style="margin-bottom:4px">Top risks</div>{risk_html}</aside>'
        "</section>"
    )
    exps = [x for x in d.get("experiments") or [] if x.get("stage", "trial") != "landmark"]
    ok = sum(1 for x in exps if x.get("status") == "ok")
    used = d.get("budget_used") or {}
    req = d.get("budget_requested") or {}
    pending = sum(1 for f in d.get("findings") or [] if _decision(d, f["id"]).get("state") == "pending")
    fams = len({x.get("family") for x in exps})
    t_lim = req.get("time_s")
    stats = [
        ("Configurations", f"{ok}<small> / {len(exps)} ok</small>" if exps else "0", f"{fams} famil{'y' if fams == 1 else 'ies'}"),
        ("Fits", hnum(used.get("fits")) if used.get("fits") is not None else "—",
         f"{hnum(used.get('env_steps'))} env steps" if used.get("env_steps") else
         (f"{hnum(used.get('rows_fitted'))} rows fitted" if used.get("rows_fitted") else "")),
        ("Wall time", _duration(used.get("elapsed_s")), f"of {_duration(t_lim)} budget" if _isnum(t_lim) else "no limit"),
        ("Findings", str(len(d.get("findings") or [])), f"{pending} awaiting decision"),
    ]
    strip = "".join(f'<div><span class="eyebrow">{k}</span><b>{v}</b><small>{e(s)}</small></div>' for k, v, s in stats)
    return hero + f'<div class="stats">{strip}</div>'


# ---------------------------------------------------------------------------
# Understanding the data
# ---------------------------------------------------------------------------

def _sec_columns(cols: List[Dict[str, Any]], d: Dict[str, Any]) -> str:
    excluded = set(((d.get("profile") or {}).get("sections") or {}).get("excluded_columns") or [])
    rows = []
    for c in cols:
        miss = c.get("missing_fraction")
        miss_html = (svg.mini_bar(miss, "warn" if (miss or 0) > 0.2 else "") + hnum(miss)) if _isnum(miss) else _DASH
        name = f"<b>{e(c.get('name'))}</b>"
        if c.get("name") in excluded:
            name += '<span class="sub">excluded from experiments</span>'
        if c.get("reason"):
            name += f'<span class="sub">{e(c["reason"])}</span>'
        rows.append({"column": name, "type": e(_human(c.get("type") or "")),
                     "confidence": e(c.get("confidence") or "—"), "stored as": e(c.get("stored_as") or "—"),
                     "unique": hnum(c.get("n_unique")), "missing": miss_html})
    return _table(rows, raw=list(rows[0].keys()) if rows else (), num_cols=("unique", "missing"))


def _sec_target(t: Dict[str, Any]) -> str:
    chart = ""
    if t.get("classes") and t.get("class_counts") and len(t["classes"]) == len(t["class_counts"]):
        chart = svg.share_bar(list(zip(t["classes"], t["class_counts"])), title="Class balance")
    return chart + _spec(t, skip=("classes", "class_counts"))


def _sec_leakage(lk: Dict[str, Any], d: Dict[str, Any]) -> str:
    flagged = {f["id"].split("col=", 1)[1] for f in d.get("findings") or []
               if f["id"].startswith("leakage.") and "col=" in f["id"]}
    sf = lk.get("single_feature") or []
    out = ""
    if sf and all(isinstance(r, dict) for r in sf):
        val_key = "skill" if any("skill" in r for r in sf) else "score"
        rows = sorted(sf, key=lambda r: -(r.get(val_key) or 0))[:30]
        full = lk.get("full_model_skill")
        out += svg.bars(
            [{"label": r.get("column"), "value": r.get(val_key),
              "tone": "neg" if r.get("column") in flagged else "",
              "note": f"score {svg.fmt(r.get('score'))}" if val_key == "skill" and _isnum(r.get("score")) else ""}
             for r in rows],
            title=f"Single-column {val_key}", direction="flagged columns in red",
            threshold=full if _isnum(full) else None, threshold_label="full model")
        out += ('<p class="fig-note">How well each column predicts the target on its own. A single column that '
                'gets close to the full model usually means it is derived from the target.</p>')
    rest = {k: v for k, v in lk.items() if k != "single_feature"}
    return out + (_spec(rest) if rest else "")


def _sec_landmarks(lm: Dict[str, Any], d: Dict[str, Any]) -> str:
    has_exp = any(x.get("stage") == "landmark" for x in d.get("experiments") or [])
    out = ""
    scores, ivs = lm.get("scores") or {}, lm.get("intervals") or {}
    if scores and not has_exp:
        rows = [{"label": k, "mean": v, "lo": (ivs.get(k) or [None, None])[0], "hi": (ivs.get(k) or [None, None])[1],
                 "tone": "hi" if k == lm.get("best") else ""} for k, v in scores.items()]
        rows.sort(key=lambda r: -(r["mean"] if _isnum(r["mean"]) else -math.inf))
        out += svg.forest(rows, title=f"{lm.get('metric', '')} by landmark", direction="higher is better &#8594;",
                          reference=scores.get("baseline"))
    flags = {k: v for k, v in lm.items() if isinstance(v, bool)}
    if flags:
        out += _spec(flags)
    other = {k: v for k, v in lm.items() if k not in flags and k not in ("scores", "intervals", "verdicts")}
    if other:
        out += _spec(other)
    if lm.get("verdicts"):
        out += f'<details><summary>pairwise verdicts</summary><div class="dbody">{_spec(lm["verdicts"])}</div></details>'
    return out


def _sec_rollout(ro: Dict[str, Any]) -> str:
    out = ""
    hg = ro.get("history_gain")
    scal = {k: v for k, v in ro.items() if k != "history_gain"}
    out += _spec(scal)
    if isinstance(hg, dict) and hg:
        iv = hg.get("interval") or [None, None]
        out += '<div class="gauge-row">' + svg.forest(
            [{"label": "History gain", "sub": "R² of the observation change",
              "mean": hg.get("gain"), "lo": iv[0], "hi": iv[1],
              "tone": "neg" if (_isnum(iv[0]) and iv[0] > 0.10) else ""}],
            title="Partial observability probe", direction="flag above 0.10",
            reference=0.10, include=[0.0]) + "</div>"
        r2 = _finite_list(hg.get("r2_change_current_only"))
        bits = {"p-value": hg.get("p"), "rows": hg.get("rows")}
        if r2:
            bits["dims (current obs)"] = len(r2)
            bits["median R² (current obs)"] = sorted(r2)[len(r2) // 2]
        out += _spec(bits)
        if r2 and min(r2) < -10:
            out += ('<p class="fig-note">Some per-dimension R² values are far below zero: those observation '
                    'dimensions barely change under a random policy, so their R² is numerically unstable. '
                    'The gain uses the largest per-dimension improvement and is not affected.</p>')
    return out


def _sec_structure(st: Dict[str, Any]) -> str:
    out = _spec(st, skip=("time_tests",))
    tt = st.get("time_tests") or []
    if tt and all(isinstance(r, dict) for r in tt):
        rows = [{"label": r.get("column"), "mean": r.get("gap"),
                 "lo": (r.get("interval") or [None, None])[0], "hi": (r.get("interval") or [None, None])[1]}
                for r in tt]
        out += '<div class="gauge-row">' + svg.forest(
            rows, title="Order / time drift tests", direction="0 = no drift",
            reference=0.0, rope=st.get("rope")) + "</div>"
    return out


def _sec_spaces(sp: Dict[str, Any]) -> str:
    if all(isinstance(v, dict) for v in sp.values()):
        return "".join(f'<div style="margin-bottom:14px"><div class="eyebrow" style="margin-bottom:6px">'
                       f'{e(_human(k))}</div>{_spec(v)}</div>' for k, v in sp.items())
    return _spec(sp)


def _sec_list(items: Any, empty: str) -> str:
    if not items:
        return f'<p class="empty">{e(empty)}</p>'
    return '<div class="vals mono">' + "".join(f"<span>{e(x)}</span>" for x in items) + "</div>"


_SECTION_NOTES = {
    "columns": "Type inferred for each column, with how it is stored.",
    "target": "What is being predicted and how it is scored.",
    "structure": "How rows relate to each other, which decides the split.",
    "quality": "Missing values, duplicates and outliers.",
    "leakage": "Columns that predict the target suspiciously well.",
    "landmarks": "Cheap probe models that reveal the problem's shape.",
    "shift": "Differences between the training rows and the rows to predict.",
    "spaces": "Observation and action spaces.",
    "rollout": "A random policy run, used as the floor every algorithm must beat.",
    "trials": "How each algorithm trial was run.",
    "applied_findings": "Findings applied inside discovery's own experiments.",
    "excluded_columns": "Columns left out of every experiment.",
    "meta_features": "Summary statistics recorded for cross-task learning.",
}


def _understanding(d: Dict[str, Any], n: int) -> str:
    p = d.get("profile") or {}
    top = {"rows / steps available": p.get("n_total"), "used for discovery": p.get("n_sampled"),
           "fingerprint": (p.get("fingerprint") or "")[:16] or None}
    top.update({k: v for k, v in (d.get("input_summary") or {}).items() if v is not None})
    body = [_block("Overview", _spec({k: v for k, v in top.items() if v is not None}))]
    if p.get("sampling"):
        body.append(_block("Sampling", _spec(p["sampling"]), "How the rows used for discovery were chosen."))
    for name, sec in (p.get("sections") or {}).items():
        if name == "features":
            continue
        title = _human(name).capitalize()
        note = _SECTION_NOTES.get(name, "")
        if name == "columns" and isinstance(sec, list):
            content = _sec_columns(sec, d)
        elif name == "target" and isinstance(sec, dict):
            content = _sec_target(sec)
        elif name == "leakage" and isinstance(sec, dict):
            content = _sec_leakage(sec, d)
        elif name == "landmarks" and isinstance(sec, dict):
            content = _sec_landmarks(sec, d)
        elif name == "rollout" and isinstance(sec, dict):
            content = _sec_rollout(sec)
        elif name == "structure" and isinstance(sec, dict):
            content = _sec_structure(sec)
        elif name == "spaces" and isinstance(sec, dict):
            content = _sec_spaces(sec)
        elif name in ("applied_findings", "excluded_columns"):
            content = _sec_list(sec, "none")
        elif name == "meta_features":
            content = f'<details><summary>show {len(sec or {})} values</summary><div class="dbody">{_spec(sec or {})}</div></details>'
        elif isinstance(sec, list) and sec and all(isinstance(r, dict) for r in sec):
            content = _table(sec)
        elif isinstance(sec, dict):
            if not sec:
                content = '<p class="empty">nothing to report</p>'
            else:
                content = _spec(sec)
        else:
            content = f"<p>{_value(sec)}</p>"
        body.append(_block(title, content, note))
    return _section("understanding", n, "Understanding the data", "".join(body),
                    "What discovery learned about the data before comparing any models.")


# ---------------------------------------------------------------------------
# Findings
# ---------------------------------------------------------------------------

def _evidence_html(ev: Dict[str, Any]) -> str:
    bits = {
        "test": ev.get("test"), "statistic": ev.get("statistic"), "null value": ev.get("null_value"),
        "p-value": ev.get("p_value"), "interval": interval(ev.get("interval")) if ev.get("interval") else None,
        "effect size": ev.get("effect_size"), "n": ev.get("n"), "seed": ev.get("seed"),
    }
    kv = {k: v for k, v in bits.items() if v is not None}
    details = ev.get("details") or {}
    return _spec(kv) + (f'<div style="margin-top:8px">{_spec(details)}</div>' if details else "")


def _finding_card(d: Dict[str, Any], f: Dict[str, Any]) -> str:
    dec = _decision(d, f["id"])
    state = dec.get("state", "pending")
    sev = f["severity"]
    act = f.get("suggested_action")
    act_html = ""
    if act:
        params = ", ".join(f"{k}={v!r}" for k, v in (act.get("params") or {}).items())
        act_html = f'<p class="f-action">Suggested action <code>{e(act["kind"])}({e(params)})</code>'
        if f.get("default_applied"):
            act_html += ' <span class="muted">— already applied in discovery\'s own experiments</span>'
        act_html += "</p>"
    basis = f'<p class="f-basis">{e(f["confidence_basis"])}</p>' if f.get("confidence_basis") else ""
    ev_html = "".join(f'<details><summary>evidence · {e(ev.get("test"))}</summary>'
                      f'<div class="dbody">{_evidence_html(ev)}</div></details>'
                      for ev in f.get("evidence") or [])
    note = f'<span>note: {e(dec.get("note"))}</span>' if dec.get("note") else ""
    how = (f'<details><summary>accept / reject</summary><div class="dbody">'
           f'{_code("report.accept(" + repr(f["id"]) + ")" + chr(10) + "report.reject(" + repr(f["id"]) + ", note=" + chr(34) + "why" + chr(34) + ")")}'
           f'</div></details>')
    return (
        f'<article class="finding sev-{e(sev)}">'
        f'<div class="f-side"><span class="sevtag sev-{e(sev)}"><i class="sq"></i>{e(sev)}</span>'
        f'<span class="cat">{e(_human(f["category"]))}</span></div>'
        f'<div class="f-main"><p class="f-stmt">{e(f["statement"])}</p>'
        f'<div class="f-meta"><code>{e(f["id"])}</code><span>confidence {e(f.get("confidence"))}</span>'
        f'<span class="dec-{e(state)}">decision {e(state)}</span>{note}</div>'
        f'{basis}{act_html}<div class="f-tools">{ev_html}{how}</div></div>'
        "</article>"
    )


def _risks(d: Dict[str, Any], n: int) -> str:
    fs = [f for f in _sorted_findings(d) if f.get("category") != "features"]
    if not fs:
        return _section("risks", n, "Findings and risks", '<p class="empty">No findings.</p>')
    body = ('<p class="callout">Nothing below is applied automatically. Accept or reject each finding by id; '
            '<code>report.build()</code> applies only accepted ones.</p>'
            '<div class="findings">' + "".join(_finding_card(d, f) for f in fs) + "</div>")
    return _section("risks", n, "Findings and risks", body,
                    f"{len(fs)} finding{'s' if len(fs) != 1 else ''}, most severe first.")


def _features(d: Dict[str, Any], n: int) -> str:
    sec = ((d.get("profile") or {}).get("sections") or {}).get("features")
    fs = [f for f in _sorted_findings(d) if f.get("category") == "features"]
    if not sec and not fs:
        return ""
    parts = []
    if fs:
        parts.append('<div class="findings">' + "".join(_finding_card(d, f) for f in fs) + "</div>")
    tested = (sec or {}).get("tested") or []
    if tested:
        chart_rows = [{"label": t.get("family"), "sub": (t.get("trigger") or {}).get("test"),
                       "mean": t.get("gain"), "lo": (t.get("gain_interval") or [None, None])[0],
                       "hi": (t.get("gain_interval") or [None, None])[1],
                       "tone": "pos" if t.get("recommended") else _CMP_TONE.get(t.get("verdict") or "", "")}
                      for t in tested]
        chart = svg.forest(chart_rows, title="gain from adding the family", direction="0 = no change",
                           reference=0.0, rope=(sec or {}).get("rope"))
        rows = [{"family": t.get("family"), "triggered by": (t.get("trigger") or {}).get("test"),
                 "gain": t.get("gain"), "95% CI": interval(t.get("gain_interval")) if t.get("gain_interval") else None,
                 "p (Holm)": t.get("p_holm"), "folds improved": t.get("folds_improved"),
                 "verdict": t.get("verdict") or t.get("status"),
                 "recommended": "yes" if t.get("recommended") else "no"} for t in tested]
        parts.append(_block("Families tested", chart + _table(rows, list(rows[0].keys())),
                            f"Probe model: {e((sec or {}).get('probe_family') or '—')}."))
    elif not fs:
        parts.append('<p class="empty">No property of the data suggested a feature family to try.</p>')
    scal = (sec or {}).get("scaling") or {}
    if scal.get("tested"):
        chart_rows = [{"label": t.get("method"), "sub": ", ".join((t.get("columns") or [])[:5]),
                       "mean": t.get("gain"), "lo": (t.get("gain_interval") or [None, None])[0],
                       "hi": (t.get("gain_interval") or [None, None])[1],
                       "tone": "pos" if t.get("recommended") else ""} for t in scal["tested"]]
        rows = [{"scaler": t.get("method"), "columns": ", ".join((t.get("columns") or [])[:5]),
                 "gain vs standard": t.get("gain"),
                 "95% CI": interval(t.get("gain_interval")) if t.get("gain_interval") else None,
                 "p (Holm)": t.get("p_holm"), "verdict": t.get("verdict") or t.get("status"),
                 "recommended": "yes" if t.get("recommended") else "no"} for t in scal["tested"]]
        parts.append(_block("Scalers tested",
                            svg.forest(chart_rows, title="gain vs standard scaling", direction="0 = no change",
                                       reference=0.0) + _table(rows, list(rows[0].keys())),
                            e(scal.get("note") or "")))
    elif scal.get("note"):
        parts.append(f'<p class="fig-note">Scaling: {e(scal["note"])}.</p>')
    for note in (sec or {}).get("not_tried") or []:
        parts.append(f'<p class="fig-note">Not tried: {e(", ".join(note.get("families") or []))} — '
                     f'{e(note.get("reason"))}</p>')
    parts.append(_expressions((sec or {}).get("expressions")))
    return _section("features", n, "Feature opportunities", "".join(parts),
                    "Kinds of features worth engineering. Each was triggered by a property of the data and kept "
                    "only if adding it improved the model on the same folds. Not applied unless accepted.")


# ---------------------------------------------------------------------------
# Families and comparisons
# ---------------------------------------------------------------------------

def _expressions(ex: Optional[Dict[str, Any]]) -> str:
    """Expression Discovery: data budget, search funnel, confirmation table, null replicates."""
    if not ex:
        return ""
    status = ex.get("status")
    if status != "ok":
        return _block("Expression discovery",
                      f'<p class="empty">Not run: {e(status)} — {e(ex.get("reason"))}.</p>')
    out = []
    budget = {"search rows": ex.get("search_rows"), "confirmation rows (sealed)": ex.get("confirmation_rows"),
              "confirmation carve": ex.get("confirmation_carve"), "episodes": ex.get("episodes"),
              "confirmation seeds (fresh)": ex.get("confirmation_seeds"), "probe model": ex.get("probe_family"),
              "effort": ex.get("effort"), "units": ", ".join(f"{k}={v}" for k, v in (ex.get("units") or {}).items())
              or None}
    out.append(_spec({k: v for k, v in budget.items() if v is not None}))
    st = ex.get("search") or {}
    funnel = [{"stage": "generated", "count": st.get("generated")},
              {"stage": "rejected by the grammar", "count": st.get("invalid")},
              {"stage": "duplicate trees", "count": st.get("duplicate_tree")},
              {"stage": "degenerate values", "count": st.get("degenerate")},
              {"stage": "no new information / duplicate values", "count": st.get("duplicate_value")},
              {"stage": "screened", "count": st.get("evaluated")}]
    funnel += [{"stage": f"rung: {r.get('rung')} ({r.get('folds')} folds)", "count": r.get("kept")}
               for r in ex.get("rungs") or []]
    out.append(_table(funnel, ["stage", "count"]))
    fin = ex.get("finalists") or []
    if fin:
        chart_rows = [{"label": r.get("expression"), "sub": "confirmed" if r.get("confirmed") else r.get("verdict"),
                       "mean": r.get("gain"), "lo": (r.get("interval") or [None, None])[0],
                       "hi": (r.get("interval") or [None, None])[1],
                       "tone": "pos" if r.get("confirmed") and not r.get("overlaps") else ""} for r in fin]
        rope = fin[0].get("rope")
        rows = [{"expression": r.get("expression"), "complexity": r.get("complexity"),
                 "search gain": r.get("search_gain"), "confirmation gain": r.get("gain"),
                 "95% CI": interval(r.get("interval")) if r.get("interval") else None,
                 "p (Holm)": r.get("p_holm"),
                 ("seeds +" if ex.get("confirmation_seeds") else "blocks +"): r.get("blocks_positive"),
                 "verdict": r.get("verdict"),
                 "result": "confirmed" if r.get("confirmed") and not r.get("overlaps") else
                 (r.get("reason") or "not confirmed")} for r in fin]
        out.append(svg.forest(chart_rows, title="gain on the sealed confirmation rows", direction="0 = no change",
                              reference=0.0, rope=rope))
        out.append(_table(rows, list(rows[0].keys())))
    else:
        out.append('<p class="empty">No candidate survived the search rungs with a positive gain; nothing was '
                   'sent to confirmation.</p>')
    top = ex.get("top_screened") or []
    if top:
        out.append("<details><summary>Best screened expressions (search partition only)</summary>"
                   + _table(top, ["expression", "score", "family", "complexity"]) + "</details>")
    nr = ex.get("null_replicates")
    if nr:
        out.append(f'<p class="fig-note">Null calibration on this data: {e(nr.get("with_a_confirmed_expression"))} '
                   f'of {e(nr.get("replicates"))} searches on a target with its link to the features broken '
                   f'confirmed an expression (rate {e(num(nr.get("rate"), 3))}).</p>')
    note = ("Expressions are built from a typed grammar (features only; temporal operators read only earlier rows), "
            "searched on the search rows, and tested once on confirmation rows the search never saw. "
            "A confirmed expression is a predictive transformation, not a claim about how the data were generated.")
    return _block("Expression discovery", "".join(out), e(note))


def _random_reference(d: Dict[str, Any]) -> Optional[float]:
    secs = (d.get("profile") or {}).get("sections") or {}
    for path in (("trials", "random_return"), ("rollout", "random_return_mean")):
        v = (secs.get(path[0]) or {}).get(path[1]) if isinstance(secs.get(path[0]), dict) else None
        if _isnum(v) and math.isfinite(v):
            return float(v)
    return None


def _families(d: Dict[str, Any], n: int) -> str:
    exps = d.get("experiments") or []
    rec = d.get("recommendation") or {}
    if not exps:
        return _section("families", n, "Families tried", '<p class="empty">No experiments were run.</p>')
    by_stage: Dict[str, List[Dict[str, Any]]] = {}
    for x in exps:
        by_stage.setdefault(x.get("stage", "trial"), []).append(x)
    parts = []
    rand = _random_reference(d) if d.get("domain") == "rl" else None
    titles = {"trial": ("Short trials", "Every candidate on the same folds or seeds."),
              "confirm": ("Confirmation", "The leaders re-scored on held-out data."),
              "landmark": ("Landmark probes", "Cheap models that reveal the problem's shape.")}
    stages = [s for s in ("trial", "confirm", "landmark") if s in by_stage] + \
             [s for s in by_stage if s not in ("trial", "confirm", "landmark")]
    for stage in stages:
        group = by_stage[stage]
        hib = bool(group[0].get("higher_is_better", True))
        metric = group[0].get("metric", "")
        ok = [x for x in group if x.get("status") == "ok" and x.get("mean") is not None]
        ok.sort(key=lambda x: x["mean"], reverse=hib)
        rows = []
        for x in ok:
            iv = x.get("interval") or [None, None]
            rows.append({"label": x["family"], "sub": _cfg_text(x.get("config") or {}, x["family"]),
                         "mean": x["mean"], "lo": iv[0], "hi": iv[1], "points": _finite_list(x.get("scores")),
                         "tone": "hi" if stage != "landmark" and _is_recommended(x, rec) else ""})
        if rand is not None and stage == "trial" and rows:
            rows.append({"label": "random policy", "sub": "floor every algorithm must beat",
                         "mean": rand, "tone": "ref", "note": "reference"})
        direction = "higher is better &#8594;" if hib else "&#8592; lower is better"
        chart = svg.forest(rows, title=f"{metric} · mean and 95% CI", direction=direction,
                           legend="ticks = individual folds / seeds") if rows else ""
        table_rows = []
        for x in sorted(group, key=lambda x: (x.get("status") != "ok",
                                              -(x.get("mean") or 0) if hib else (x.get("mean") or 0))):
            st = x.get("status") or ""
            fam = f"<b>{e(x['family'])}</b>"
            sub = _cfg_text(x.get("config") or {}, x["family"])
            if sub:
                fam += f'<span class="sub">{e(sub)}</span>'
            status = f'<span class="status {"ok" if st == "ok" else "bad"}"><i></i>{e(_human(st))}</span>'
            if x.get("error"):
                status += f'<span class="err">{e(x["error"])}</span>'
            table_rows.append({
                "family": fam, "mean": hnum(x.get("mean")), "95% CI": hinterval(x.get("interval")),
                "folds": hnum(len(x.get("scores") or [])), "fit time": _duration(x.get("fit_time_s")),
                "stop": e(", ".join(sorted(set(x.get("stop_reasons") or [])))) or _DASH, "status": status,
                "_cls": "hi" if stage != "landmark" and _is_recommended(x, rec) else "",
            })
        cols = ["family", "mean", "95% CI", "folds", "fit time", "stop", "status"]
        table = _table(table_rows, cols, raw=cols, num_cols=("mean", "95% CI", "folds", "fit time"))
        title, note = titles.get(stage, (_human(stage).capitalize(), ""))
        if stage == "landmark":
            table = f'<details><summary>table</summary><div class="dbody">{table}</div></details>'
        parts.append(_block(title, chart + table, note))

    comps = d.get("comparisons") or []
    if comps:
        rows = []
        for c in comps:
            iv = c.get("delta_interval") or [None, None]
            ph = c.get("p_holm") if c.get("p_holm") is not None else c.get("p_value")
            rows.append({"label": f"{_key_label(c['a'])} vs {_key_label(c['b'])}",
                         "sub": _key_sub(c["a"]) if _key_sub(c["a"]) else "",
                         "mean": c.get("delta_mean"), "lo": iv[0], "hi": iv[1], "rope": c.get("rope"),
                         "tone": _CMP_TONE.get(c.get("verdict") or "", ""),
                         "value": signed(c.get("delta_mean")),
                         "note": (c.get("verdict") or "") + (f" · p {svg.fmt(ph)}" if _isnum(ph) else "")})
        chart = svg.forest(rows, title="difference · first minus second, 95% CI",
                           direction="&#8592; first worse &#183; first better &#8594;", reference=0.0,
                           legend="band = ROPE (practically equal)")
        crow = [{
            "comparison": f"{_key_label(c['a'])} vs {_key_label(c['b'])}",
            "Δ (first − second)": c.get("delta_mean"), "95% CI": interval(c.get("delta_interval")),
            "ROPE ±": c.get("rope"),
            "verdict": f'<span class="vt v-{e(c.get("verdict"))}">{e(c.get("verdict"))}</span>',
            "p (Holm)": c.get("p_holm"), "pairs": c.get("n_pairs"), "method": _human(c.get("method") or ""),
        } for c in comps]
        tbl = _table(crow, raw=("verdict",))
        parts.append(_block("Paired comparisons", chart +
                            f'<details><summary>table</summary><div class="dbody">{tbl}</div></details>',
                            "Same folds or seeds for every family. Differences inside the shaded band do not "
                            "matter in practice."))
    return _section("families", n, "Families tried", "".join(parts),
                    "Each family's score with its 95% interval; the recommended configuration is highlighted.")


# ---------------------------------------------------------------------------
# Recommendation, plan, limitations
# ---------------------------------------------------------------------------

def _recommendation(d: Dict[str, Any], n: int) -> str:
    rec = d.get("recommendation")
    if not rec:
        return _section("recommendation", n, "Recommendation and why",
                        '<p class="empty">No recommendation was produced.</p>')
    v = rec.get("verdict", "undetermined")
    head = (f'<p style="margin:0 0 22px;display:flex;gap:14px;align-items:center;flex-wrap:wrap">'
            f'<span class="verdict v-{e(v)}"><i></i>{e(_VERDICT_TEXT.get(v, v))}</span>'
            f'<b style="font-size:20px;letter-spacing:-0.01em">{e(rec.get("family") or "no single family")}</b></p>')
    parts = [head]
    if rec.get("config"):
        parts.append(_block("Configuration", _spec(rec["config"])))
    if rec.get("expected_score") is not None:
        parts.append(_block("Expected score", _spec({
            "metric": rec.get("metric"), "estimate": rec.get("expected_score"),
            "95% interval": interval(rec.get("expected_interval"))})))
    if rec.get("rationale"):
        parts.append(_block("Why", '<ol class="why">' + "".join(f"<li><span>{e(r)}</span></li>"
                                                              for r in rec["rationale"]) + "</ol>"))
    if rec.get("conditions"):
        parts.append(_block("Conditions", '<ul class="conds">' + "".join(f"<li>{e(c)}</li>"
                                                                       for c in rec["conditions"]) + "</ul>",
                            "The recommendation holds only if these are true."))
    if rec.get("alternatives"):
        parts.append(_block("Alternatives", _sec_list(rec["alternatives"], "none"),
                            "Families discovery could not separate from the leader."))
    return _section("recommendation", n, "Recommendation and why", "".join(parts))


def _plan(d: Dict[str, Any], n: int) -> str:
    steps = d.get("plan") or []
    if not steps:
        return _section("plan", n, "Suggested plan", '<p class="empty">No plan.</p>')
    items = []
    for s in steps:
        refs = s.get("finding_refs") or []
        ref = f'<p class="refs">from {e(", ".join(refs))}</p>' if refs else ""
        code = _code(s["code"]) if s.get("code") else ""
        items.append(f'<li><div><div class="kind">{e(s["kind"])}</div><p class="desc">{e(s["description"])}</p>'
                     f'{ref}{code}</div></li>')
    return _section("plan", n, "Suggested plan", f'<ol class="plan">{"".join(items)}</ol>')


def _meter(label: str, used: Any, limit: Any, fmt=hnum) -> str:
    has_lim = _isnum(limit) and limit > 0
    frac = (used / limit) if has_lim and _isnum(used) else None
    bar = (f'<div class="bar{" over" if frac and frac > 1 else ""}"><i style="width:{min(frac, 1) * 100:.1f}%"></i></div>'
           if frac is not None else '<div class="bar" style="opacity:.45"></div>')
    lim = f"<small> / {fmt(limit)}</small>" if has_lim else "<small> · no limit</small>"
    return f'<div class="meter"><span class="k">{e(label)}</span>{bar}<span class="v">{fmt(used)}{lim}</span></div>'


def _budget(req: Dict[str, Any], used: Dict[str, Any]) -> str:
    pairs = [("time", "elapsed_s", "time_s", _duration), ("fits", "fits", "max_fits", hnum),
             ("env steps", "env_steps", "env_steps", hnum), ("rows fitted", "rows_fitted", "max_rows", hnum)]
    meters, seen_u, seen_r = [], set(), set()
    for label, uk, rk, f in pairs:
        u, r = used.get(uk), req.get(rk)
        if u is None and r is None:
            continue
        if not u and r is None:
            continue
        seen_u.add(uk)
        seen_r.add(rk)
        meters.append(_meter(label, u if u is not None else 0, r, f))
    out = "".join(meters) if meters else ""
    cuts = used.get("cuts") or []
    if cuts and all(isinstance(c, dict) for c in cuts):
        out += ('<div style="margin-top:18px"><div class="eyebrow" style="margin-bottom:6px">'
                f'Cut for budget · {len(cuts)}</div>{_table(cuts)}</div>')
    rest_u = {k: v for k, v in used.items() if k not in seen_u and k != "cuts"}
    rest_r = {k: v for k, v in req.items() if k not in seen_r and v is not None}
    if rest_u or rest_r:
        out += f'<div style="margin-top:14px">{_spec({**{"requested " + k: v for k, v in rest_r.items()}, **rest_u})}</div>'
    return out or '<p class="empty">No budget recorded.</p>'


def _limits(d: Dict[str, Any], n: int) -> str:
    lim = d.get("limitations") or []
    lim_html = ('<ul class="limits">' + "".join(f"<li>{e(x)}</li>" for x in lim) + "</ul>") if lim \
        else '<p class="empty">None recorded.</p>'
    repro = {"seed": d.get("seed"), "tensor-optix": d.get("tensor_optix_version"),
             "report schema": d.get("schema_version"),
             "data fingerprint": (d.get("profile") or {}).get("fingerprint")}
    repro.update(d.get("provenance") or {})
    body = (_block("Limitations", lim_html, "What this report cannot tell you.")
            + _block("Budget", _budget(d.get("budget_requested") or {}, d.get("budget_used") or {}),
                     "Requested limits against what discovery used.")
            + _block("Reproducibility", _spec({k: v for k, v in repro.items() if v is not None})
                     + '<p class="fig-note">Load this report back in Python with '
                       "<code>DiscoveryReport.from_html(path)</code>.</p>"))
    return _section("limits", n, "Limitations, budget and reproducibility", body)


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

def render_html(d: Dict[str, Any]) -> str:
    has_features = bool(((d.get("profile") or {}).get("sections") or {}).get("features")) or \
        any(f.get("category") == "features" for f in d.get("findings") or [])
    order = [("understanding", "Understanding", _understanding), ("risks", "Findings", _risks)]
    if has_features:
        order.append(("features", "Features", _features))
    order += [("families", "Families tried", _families), ("recommendation", "Recommendation", _recommendation),
              ("plan", "Plan", _plan), ("limits", "Limits & budget", _limits)]
    sections = [fn(d, i + 1) for i, (_, _, fn) in enumerate(order)]
    nav = _nav([("summary", "Summary")] + [(sid, t) for sid, t, _ in order])
    footer = ('<footer><span>Generated by tensor-optix discovery</span>'
              "<span>Statistics are estimates from a sample of the data. Nothing in this report was applied "
              "to your data or models.</span></footer>")
    body = (_masthead(d) + '<div class="layout">' + nav + "<main>" + _summary(d) + "".join(sections)
            + footer + "</main></div>")
    return PAGE.format(version=e(d.get("tensor_optix_version")), title="Discovery report",
                       css=CSS, body=body, data=embed_json(d))


def render_text(d: Dict[str, Any]) -> str:
    rec = d.get("recommendation") or {}
    lines = ["tensor-optix discovery report", "=" * 30]
    v = rec.get("verdict", "undetermined")
    lines.append(f"Recommendation: {rec.get('family') or 'none'}  [{_VERDICT_TEXT.get(v, v)}]")
    if rec.get("expected_score") is not None:
        lines.append(f"  expected {rec.get('metric')}: {num(rec['expected_score'])} "
                     f"(95% CI {interval(rec.get('expected_interval'))})")
    for r in rec.get("rationale") or []:
        lines.append(f"  - {r}")
    fs = _sorted_findings(d)
    lines.append("")
    lines.append(f"Findings ({len(fs)}):")
    for f in fs:
        state = _decision(d, f["id"]).get("state", "pending")
        lines.append(f"  [{f['severity'].upper():8s}] {f['statement']}")
        lines.append(f"             id={f['id']}  decision={state}")
    if d.get("limitations"):
        lines.append("")
        lines.append("Limitations:")
        lines.extend(f"  - {x}" for x in d["limitations"])
    return "\n".join(lines)
