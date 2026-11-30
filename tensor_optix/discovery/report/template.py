"""
The static HTML template for discovery reports.

Kept as Python string constants (not a package-data file) so it always ships
with the wheel. Self-contained: inline CSS, no JavaScript, no external fonts
or scripts -- the page works offline and can be attached to an email.
Light / dark follow ``prefers-color-scheme``; print styles expand everything.
"""

CSS = r"""
:root {
  --bg: #f6f5f1; --surface: #ffffff; --sunk: #efede7;
  --ink: #15171b; --ink-2: #3b4049; --muted: #6a707b; --faint: #9a9fa8;
  --line: #e3e0d8; --line-2: #d2cec4;
  --accent: #1d5c4a; --accent-ink: #ffffff; --accent-soft: #e3efe9;
  --pos: #1f7a52; --neg: #b3431f; --warn: #a8690b; --crit: #b8302a; --adv: #5b45b0; --info: #6a707b;
  --track: #ebe8e1; --grid: #dedad1; --rope: rgba(29, 92, 74, 0.16);
  --code-bg: #16181c; --code-ink: #e6e3da; --code-muted: #8b8f98;
  --sans: "Inter", "SF Pro Text", -apple-system, BlinkMacSystemFont, "Segoe UI Variable Text", "Segoe UI", system-ui, sans-serif;
  --mono: "JetBrains Mono", "SF Mono", "Cascadia Mono", "Cascadia Code", ui-monospace, Menlo, Consolas, monospace;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0f1012; --surface: #16181b; --sunk: #1b1d21;
    --ink: #ecebe6; --ink-2: #c4c4c0; --muted: #8f939b; --faint: #676b73;
    --line: #26292e; --line-2: #33373d;
    --accent: #6fcba5; --accent-ink: #0f1012; --accent-soft: #17302a;
    --pos: #6fcba5; --neg: #f08a63; --warn: #e9b35a; --crit: #ff7b72; --adv: #b4a3ff; --info: #8f939b;
    --track: #1f2226; --grid: #2a2d33; --rope: rgba(111, 203, 165, 0.12);
    --code-bg: #0a0b0c; --code-ink: #e6e3da; --code-muted: #7b7f87;
  }
}
* { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; scroll-behavior: smooth; }
body {
  margin: 0; background: var(--bg); color: var(--ink);
  font: 15px/1.6 var(--sans); font-feature-settings: "ss01", "cv11";
  -webkit-font-smoothing: antialiased; text-rendering: optimizeLegibility;
}
a { color: inherit; }
code, pre, .mono { font-family: var(--mono); font-feature-settings: "zero" 0; }
.num, .tnum { font-variant-numeric: tabular-nums; }
.muted { color: var(--muted); }
.dash { color: var(--faint); }

/* ---- frame ---------------------------------------------------------- */
.page { max-width: 1180px; margin: 0 auto; padding: 0 28px 80px; }
.masthead { display: flex; flex-wrap: wrap; align-items: flex-end; justify-content: space-between;
  gap: 18px 40px; padding: 40px 0 26px; border-bottom: 1px solid var(--ink); }
.brand { font: 500 12px/1 var(--mono); letter-spacing: 0.04em; color: var(--muted); margin-bottom: 14px; }
.brand b { color: var(--ink); font-weight: 600; }
.masthead h1 { font-size: 34px; line-height: 1.05; letter-spacing: -0.025em; font-weight: 680; margin: 0; }
.meta { display: grid; grid-template-columns: repeat(4, auto); gap: 4px 28px; }
.meta div { display: flex; flex-direction: column; }
.meta span { font: 500 10.5px/1.4 var(--mono); text-transform: uppercase; letter-spacing: 0.08em; color: var(--faint); }
.meta b { font: 500 13px/1.4 var(--mono); color: var(--ink-2); }
.layout { display: grid; grid-template-columns: 188px minmax(0, 1fr); gap: 56px; }
nav.toc { position: sticky; top: 0; align-self: start; padding: 34px 0 0; }
nav.toc ol { list-style: none; margin: 0; padding: 0; counter-reset: toc; }
nav.toc li { counter-increment: toc; }
nav.toc a { display: flex; gap: 12px; padding: 6px 0; text-decoration: none; color: var(--muted); font-size: 13.5px;
  border-left: 2px solid transparent; padding-left: 12px; margin-left: -14px; }
nav.toc a::before { content: counter(toc, decimal-leading-zero); font: 500 11px/1.9 var(--mono); color: var(--faint); }
nav.toc a:hover { color: var(--ink); border-left-color: var(--ink); }
main { min-width: 0; }

/* ---- sections ------------------------------------------------------- */
section { padding: 52px 0 8px; }
section + section { border-top: 1px solid var(--line); margin-top: 36px; }
h2 { font-size: 23px; line-height: 1.2; letter-spacing: -0.018em; font-weight: 660; margin: 0 0 6px; display: flex; gap: 14px; align-items: baseline; }
h2 .sn { font: 500 12px/1 var(--mono); color: var(--faint); letter-spacing: 0.02em; min-width: 20px; }
.lede { color: var(--muted); margin: 0 0 26px 34px; max-width: 68ch; }
h3 { font-size: 13px; font-weight: 620; margin: 0; letter-spacing: 0.005em; }
.block { display: grid; grid-template-columns: 168px minmax(0, 1fr); gap: 8px 32px; padding: 22px 0; border-top: 1px solid var(--line); }
.block:first-of-type { border-top: 0; }
.block > header h3 { color: var(--ink); }
.block > header p { margin: 4px 0 0; color: var(--muted); font-size: 12.5px; line-height: 1.5; }
.eyebrow { font: 500 10.5px/1.4 var(--mono); text-transform: uppercase; letter-spacing: 0.09em; color: var(--muted); }

/* ---- hero ----------------------------------------------------------- */
section.hero { padding: 0; }
.hero { display: grid; grid-template-columns: minmax(0, 1.55fr) minmax(0, 1fr); gap: 0; margin-top: 34px;
  background: var(--surface); border: 1px solid var(--line-2); }
.hero-main { padding: 30px 34px 30px; }
.hero-side { padding: 30px 30px; border-left: 1px solid var(--line); background: var(--sunk); }
.hero-name { font-size: 56px; line-height: 1; letter-spacing: -0.035em; font-weight: 720; margin: 10px 0 14px; overflow-wrap: anywhere; }
.hero-name.none { font-size: 30px; letter-spacing: -0.02em; }
.verdict { display: inline-flex; align-items: center; gap: 8px; font: 600 12px/1 var(--mono); text-transform: uppercase;
  letter-spacing: 0.07em; padding: 7px 10px 7px 9px; border: 1px solid currentColor; }
.verdict i { width: 7px; height: 7px; background: currentColor; display: inline-block; }
.v-clear_winner, .v-better { color: var(--pos); }
.v-tie_simplest_chosen, .v-equivalent { color: var(--accent); }
.v-undetermined { color: var(--warn); }
.v-abstain, .v-worse { color: var(--neg); }
.score { display: flex; flex-wrap: wrap; align-items: baseline; gap: 6px 16px; margin: 26px 0 6px; padding-top: 22px; border-top: 1px solid var(--line); }
.score .big { font: 600 38px/1 var(--mono); letter-spacing: -0.03em; font-variant-numeric: tabular-nums; }
.score .ci { font: 500 13px/1.4 var(--mono); color: var(--muted); }
.reasons { list-style: none; margin: 18px 0 0; padding: 0; }
.reasons li { position: relative; padding: 7px 0 7px 22px; border-top: 1px solid var(--line); color: var(--ink-2); font-size: 14.5px; }
.reasons li::before { content: ""; position: absolute; left: 2px; top: 16px; width: 9px; height: 1.5px; background: var(--ink); }
.alts { margin: 14px 0 0; font-size: 13.5px; color: var(--muted); }
.tally { margin: 14px 0 18px; display: grid; gap: 0; }
.tally div { display: grid; grid-template-columns: 1fr auto; align-items: center; padding: 9px 0; border-bottom: 1px solid var(--line); }
.tally div span { display: flex; align-items: center; gap: 10px; font-size: 13.5px; color: var(--ink-2); text-transform: capitalize; }
.tally div b { font: 600 18px/1 var(--mono); }
.tally div.zero b, .tally div.zero span { color: var(--faint); }
.risk-list { list-style: none; margin: 0; padding: 0; }
.risk-list li { padding: 8px 0; font-size: 13.5px; line-height: 1.45; display: grid; grid-template-columns: auto 1fr; gap: 10px; }
.side-note { font-size: 13px; color: var(--muted); margin: 6px 0 0; }
.stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); border: 1px solid var(--line-2); border-top: 0; background: var(--surface); }
.stats div { padding: 16px 20px; border-left: 1px solid var(--line); }
.stats div:first-child { border-left: 0; }
.stats b { display: block; font: 600 20px/1.2 var(--mono); letter-spacing: -0.02em; margin-top: 4px; font-variant-numeric: tabular-nums; }
.stats small { font: 500 11.5px/1.3 var(--mono); color: var(--faint); }

/* ---- severity marks ------------------------------------------------- */
.sq { width: 8px; height: 8px; display: inline-block; flex: none; background: var(--info); }
.sev-critical .sq, .sq.sev-critical { background: var(--crit); }
.sev-warning .sq, .sq.sev-warning { background: var(--warn); }
.sev-advisory .sq, .sq.sev-advisory { background: var(--adv); }
.sev-info .sq, .sq.sev-info { background: transparent; box-shadow: inset 0 0 0 1.5px var(--info); }
.sevtag { font: 600 10.5px/1 var(--mono); text-transform: uppercase; letter-spacing: 0.08em; display: inline-flex; align-items: center; gap: 7px; }
.sevtag.sev-critical { color: var(--crit); } .sevtag.sev-warning { color: var(--warn); }
.sevtag.sev-advisory { color: var(--adv); } .sevtag.sev-info { color: var(--info); }

/* ---- spec sheet (key / value) -------------------------------------- */
.spec { display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr)); margin: 0;
  border-top: 1px solid var(--line); border-left: 1px solid var(--line); }
.spec > div { padding: 10px 14px 11px; border-right: 1px solid var(--line); border-bottom: 1px solid var(--line); min-width: 0; background: var(--surface); }
.spec > div.wide { grid-column: 1 / -1; }
.spec dt { font: 500 10.5px/1.4 var(--mono); text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted);
  overflow-wrap: anywhere; }
.spec dd { margin: 3px 0 0; font: 500 14px/1.45 var(--mono); color: var(--ink); overflow-wrap: anywhere; font-variant-numeric: tabular-nums; }
.spec dd .txt { font-family: var(--sans); font-weight: 450; }
.nest { display: grid; grid-template-columns: max-content minmax(0, 1fr); gap: 2px 18px; font-size: 12.5px; margin-top: 4px; }
.nest > span:nth-child(odd) { color: var(--muted); }
.vals { display: flex; flex-wrap: wrap; gap: 4px 6px; }
.vals > span { padding: 1px 6px; background: var(--sunk); font-size: 12.5px; }
.range { color: var(--ink); }
.range small { color: var(--muted); font-size: 12px; }

/* ---- tables --------------------------------------------------------- */
.table-wrap { overflow-x: auto; border-top: 1px solid var(--ink); }
table { border-collapse: collapse; width: 100%; font-size: 13.5px; }
th, td { text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--line); vertical-align: top; }
th:first-child, td:first-child { padding-left: 0; }
th:last-child, td:last-child { padding-right: 0; }
th { font: 500 10.5px/1.4 var(--mono); text-transform: uppercase; letter-spacing: 0.07em; color: var(--muted); white-space: nowrap; }
td.num, th.num { text-align: right; font-family: var(--mono); font-variant-numeric: tabular-nums; white-space: nowrap; }
td.num { font-size: 13px; }
tbody tr:hover td { background: var(--sunk); }
tr.hi td:first-child { box-shadow: inset 3px 0 0 var(--accent); padding-left: 12px; }
td:first-child { min-width: 220px; }
td .sub { display: block; font: 12px/1.45 var(--mono); color: var(--muted); margin-top: 2px; overflow-wrap: anywhere; }
td .err { display: block; font-size: 12px; color: var(--neg); margin-top: 2px; }
.status { display: inline-flex; align-items: center; gap: 7px; font: 500 12px/1.4 var(--mono); white-space: nowrap; }
.status i { width: 6px; height: 6px; border-radius: 50%; background: var(--faint); }
.status.ok i { background: var(--pos); }
.status.bad i { background: var(--neg); }
.vt { font: 600 11px/1.4 var(--mono); text-transform: uppercase; letter-spacing: 0.06em; }
.more { font-size: 12.5px; color: var(--muted); margin: 8px 0 0; }

/* ---- forest plot ---------------------------------------------------- */
.forest { margin: 4px 0 26px; }
.fp-head { display: flex; justify-content: space-between; gap: 16px; padding-bottom: 10px; }
.fp-head .eyebrow:last-child { color: var(--faint); }
.fp-row { display: grid; grid-template-columns: minmax(120px, 210px) minmax(0, 1fr) 132px; gap: 18px; align-items: center;
  padding: 9px 0; border-top: 1px solid var(--line); }
.fp-row:last-of-type { border-bottom: 1px solid var(--line); }
.fp-label { min-width: 0; }
.fp-label b { display: block; font-size: 14px; font-weight: 620; overflow-wrap: anywhere; }
.fp-label small { display: block; font: 11.5px/1.4 var(--mono); color: var(--muted); overflow-wrap: anywhere; }
.fp-track { position: relative; height: 26px; }
.fp-track svg { position: absolute; inset: 0; width: 100%; height: 100%; overflow: visible; }
.fp-track .g { stroke: var(--grid); stroke-width: 1; }
.fp-track .z { stroke: var(--ink); stroke-width: 1; stroke-dasharray: 2 3; opacity: 0.55; }
.fp-track .rope { fill: var(--rope); }
.fp-track .ci { stroke: var(--ink-2); stroke-width: 2; }
.fp-track .cap { stroke: var(--ink-2); stroke-width: 1.5; }
.fp-dot { position: absolute; top: 50%; width: 11px; height: 11px; margin: -5.5px 0 0 -5.5px; border-radius: 50%;
  background: var(--surface); border: 2px solid var(--ink); }
.fp-row.hi .fp-dot, .fp-row.t-pos .fp-dot { background: var(--pos); border-color: var(--pos); }
.fp-row.t-neg .fp-dot { background: var(--neg); border-color: var(--neg); }
.fp-row.t-eq .fp-dot { background: var(--surface); border-color: var(--accent); }
.fp-row.hi .ci, .fp-row.t-pos .ci, .fp-row.t-pos .cap, .fp-row.hi .cap { stroke: var(--pos); }
.fp-row.t-neg .ci, .fp-row.t-neg .cap { stroke: var(--neg); }
.fp-val { text-align: right; font: 600 14px/1.3 var(--mono); font-variant-numeric: tabular-nums; }
.fp-val small { display: block; font-weight: 400; font-size: 11.5px; color: var(--muted); }
.fp-axis { display: grid; grid-template-columns: minmax(120px, 210px) minmax(0, 1fr) 132px; gap: 18px; }
.fp-ticks { position: relative; height: 22px; }
.fp-ticks span { position: absolute; top: 6px; transform: translateX(-50%); font: 11px/1 var(--mono); color: var(--faint); white-space: nowrap; }
.fp-legend { font: 11px/1.4 var(--mono); color: var(--faint); padding-top: 4px; text-align: right; }

.share { margin: 0 0 6px; }
.share-bar { height: 14px; }
.share-bar svg { width: 100%; height: 100%; display: block; }
.share-legend { display: flex; flex-wrap: wrap; gap: 6px 22px; margin-top: 10px; font: 12px/1.5 var(--mono); color: var(--ink-2); }
.share-legend span { display: inline-flex; align-items: center; gap: 7px; }
.share-legend i { width: 9px; height: 9px; display: inline-block; }
.share-legend b { font-weight: 600; color: var(--ink); }
.share-legend em { font-style: normal; color: var(--muted); }
.share-legend .lc-xl { margin-left: auto; color: var(--faint); }
.mini { display: inline-block; width: 64px; height: 5px; background: var(--track); position: relative; vertical-align: middle; margin-right: 8px; }
.mini i { position: absolute; left: 0; top: 0; bottom: 0; }
.lc-plot { display: grid; grid-template-columns: 52px minmax(0, 1fr); }
.lc-y { position: relative; height: 200px; }
.lc-y span { position: absolute; right: 10px; transform: translateY(50%); font: 11px/1 var(--mono); color: var(--faint); }
.lc-area { height: 200px; border-left: 1px solid var(--line-2); border-bottom: 1px solid var(--line-2); }
.lc-area svg { width: 100%; height: 100%; display: block; overflow: visible; }
.lc-area .g { stroke: var(--grid); }
.lc-x { padding-left: 52px; }
.fig-note { font-size: 12.5px; color: var(--muted); margin: 6px 0 0; max-width: 72ch; }
.gauge-row { margin-top: 18px; }

/* ---- findings ------------------------------------------------------- */
.findings { border-top: 1px solid var(--ink); }
.finding { display: grid; grid-template-columns: 132px minmax(0, 1fr); gap: 6px 28px; padding: 20px 0 18px; border-bottom: 1px solid var(--line); }
.f-side { display: flex; flex-direction: column; gap: 8px; padding-top: 3px; }
.f-side .cat { font: 500 11.5px/1.3 var(--mono); color: var(--muted); }
.f-stmt { font-size: 15.5px; font-weight: 600; line-height: 1.45; margin: 0 0 6px; letter-spacing: -0.005em; }
.f-meta { display: flex; flex-wrap: wrap; gap: 4px 18px; font: 12px/1.5 var(--mono); color: var(--muted); }
.f-meta code { color: var(--ink-2); overflow-wrap: anywhere; }
.f-meta .dec-accepted { color: var(--pos); } .f-meta .dec-rejected { color: var(--neg); text-decoration: line-through; }
.f-basis { margin: 8px 0 0; color: var(--ink-2); font-size: 14px; }
.f-action { margin: 10px 0 0; font-size: 13.5px; }
.f-action code { background: var(--sunk); padding: 2px 7px; font-size: 12.5px; }
.f-tools { display: flex; flex-wrap: wrap; gap: 4px 22px; margin-top: 10px; }
.f-tools details { flex: 1 1 100%; }
.callout { border-left: 2px solid var(--ink); padding: 2px 0 2px 16px; margin: 0 0 22px; color: var(--ink-2); font-size: 14px; max-width: 72ch; }

/* ---- disclosure ----------------------------------------------------- */
details { margin: 4px 0 0; }
details > summary { cursor: pointer; list-style: none; display: inline-flex; align-items: center; gap: 8px;
  font: 500 12px/1.6 var(--mono); color: var(--ink-2); }
details > summary::-webkit-details-marker { display: none; }
details > summary::before { content: "+"; display: inline-grid; place-items: center; width: 15px; height: 15px;
  border: 1px solid var(--line-2); font-size: 11px; line-height: 1; color: var(--muted); }
details[open] > summary::before { content: "\2212"; }
details > summary:hover { color: var(--ink); }
details > .dbody { margin: 10px 0 4px; }

/* ---- code ----------------------------------------------------------- */
code { font-size: 0.9em; }
p code, li code, .lede code { background: var(--sunk); padding: 1px 5px; }
pre { background: var(--code-bg); color: var(--code-ink); padding: 14px 18px; margin: 10px 0 0; overflow-x: auto;
  font-size: 12.5px; line-height: 1.65; }
pre .c { color: var(--code-muted); }

/* ---- recommendation / plan ----------------------------------------- */
.why { list-style: none; margin: 0; padding: 0; counter-reset: why; }
.why li { counter-increment: why; display: grid; grid-template-columns: 30px 1fr; padding: 9px 0; border-bottom: 1px solid var(--line); font-size: 14.5px; }
.why li:first-child { border-top: 1px solid var(--line); }
.why li::before { content: counter(why, decimal-leading-zero); font: 500 11.5px/2 var(--mono); color: var(--faint); }
.conds { list-style: none; margin: 0; padding: 0; }
.conds li { padding: 10px 14px; background: var(--sunk); border-left: 2px solid var(--warn); font-size: 14px; margin-bottom: 6px; }
.plan { list-style: none; margin: 0; padding: 0; counter-reset: step; }
.plan > li { counter-increment: step; display: grid; grid-template-columns: 56px minmax(0, 1fr); gap: 0 10px; padding: 20px 0; border-top: 1px solid var(--line); }
.plan > li:first-child { border-top: 1px solid var(--ink); }
.plan > li::before { content: counter(step, decimal-leading-zero); font: 600 26px/1 var(--mono); color: var(--line-2); letter-spacing: -0.04em; }
.plan .kind { font: 600 10.5px/1.4 var(--mono); text-transform: uppercase; letter-spacing: 0.09em; color: var(--accent); }
.plan .desc { margin: 4px 0 0; font-size: 15px; }
.plan .refs { margin: 4px 0 0; font: 12px/1.5 var(--mono); color: var(--muted); }

/* ---- budget / limits ----------------------------------------------- */
.meter { display: grid; grid-template-columns: 110px minmax(0, 1fr) auto; align-items: center; gap: 16px; padding: 10px 0; border-bottom: 1px solid var(--line); }
.meter:first-child { border-top: 1px solid var(--ink); }
.meter .k { font: 500 11px/1.4 var(--mono); text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
.meter .bar { height: 6px; background: var(--track); position: relative; }
.meter .bar i { position: absolute; left: 0; top: 0; bottom: 0; background: var(--ink); }
.meter .bar.over i { background: var(--neg); }
.meter .v { font: 500 13px/1.3 var(--mono); text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.meter .v small { color: var(--muted); font-weight: 400; }
.limits { list-style: none; margin: 0; padding: 0; }
.limits li { padding: 10px 0 10px 22px; border-bottom: 1px solid var(--line); position: relative; font-size: 14px; color: var(--ink-2); }
.limits li:first-child { border-top: 1px solid var(--ink); }
.limits li::before { content: "!"; position: absolute; left: 0; top: 11px; font: 700 12px/1 var(--mono); color: var(--warn); }
.empty { color: var(--muted); font-size: 14px; margin: 0; }

footer { margin-top: 64px; padding-top: 18px; border-top: 1px solid var(--ink); display: flex; flex-wrap: wrap;
  justify-content: space-between; gap: 8px 24px; font: 11.5px/1.6 var(--mono); color: var(--muted); }

/* ---- responsive / print -------------------------------------------- */
@media (max-width: 1020px) {
  .layout { grid-template-columns: 1fr; gap: 0; }
  nav.toc { position: static; padding: 16px 0 0; }
  nav.toc ol { display: flex; flex-wrap: wrap; gap: 0 18px; }
  nav.toc a { margin-left: 0; padding-left: 0; border-left: 0; }
  .meta { grid-template-columns: repeat(2, auto); }
}
@media (max-width: 760px) {
  .page { padding: 0 16px 56px; }
  .masthead h1 { font-size: 28px; }
  .hero { grid-template-columns: 1fr; }
  .hero-side { border-left: 0; border-top: 1px solid var(--line); }
  .hero-main, .hero-side { padding: 22px 20px; }
  .hero-name { font-size: 42px; }
  .stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .stats div:nth-child(3) { border-left: 0; }
  .stats div:nth-child(n+3) { border-top: 1px solid var(--line); }
  .block { grid-template-columns: 1fr; }
  .lede { margin-left: 0; }
  .finding { grid-template-columns: 1fr; }
  .f-side { flex-direction: row; align-items: center; gap: 14px; }
  .fp-row, .fp-axis { grid-template-columns: minmax(0, 1fr) 104px; gap: 4px 14px; }
  .fp-label { grid-column: 1 / -1; }
  .fp-axis > div:first-child { display: none; }
  .meter { grid-template-columns: 84px minmax(0, 1fr) auto; }
}
@media print {
  body { background: #fff; font-size: 12px; }
  .layout { grid-template-columns: 1fr; }
  nav.toc { display: none; }
  section, .finding, .block, .hero { break-inside: avoid; }
  details > *:not(summary) { display: block !important; }
  tbody tr:hover td { background: none; }
}
"""

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<meta name="generator" content="tensor-optix discovery {version}">
<title>{title}</title>
<style>{css}</style>
</head>
<body>
<div class="page">
{body}
</div>
{data}
</body>
</html>
"""
