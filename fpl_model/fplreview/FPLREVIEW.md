# FPL Review projections — weekly capture

Since 2026-12-15 (CHANGELOG §292) this replaces downloading `minutes.csv` and pasting `review_pk_share.xlsx` by hand.
FPL Review's planner loads every player's projection into the page at once; Claude saves it as JSON and part 2's first
stage, `clean_fplreview_capture.py`, writes `minutes.csv` and `penalty_share.csv` in their old format, plus
`fplreview_minutes_breakdown.csv` (start, subbed-off, subbed-on and unused chances, and availability, per fixture).

## Each week, before part 2

1. **The user** is signed in to FPL Review in Chrome (premium; never signed in by Claude).
2. **Claude** opens https://app.fplreview.com/ in a tab of its own group (Chrome shares the sign-in) and clicks
   **Projections** at the top. Check the first gameweek column is the coming gameweek.
3. In that tab, run the snippet below with `javascript_tool`. It saves `fplreview_projections_GW<nn>_capture.json` to
   Downloads. (The clipboard route, as in SOLIO.md, stalled on 2026-12-15 when the tab wasn't focused, and the JSON is
   ~4 MB; the download is the default.)
4. Move it into the gameweek's raw folder:

   ```powershell
   $gw = "GW16"; $dir = "data/raw/fplreview/2026/$gw"; New-Item -ItemType Directory -Force $dir | Out-Null
   $f = Get-ChildItem "$env:USERPROFILE\Downloads\fplreview_projections_$($gw)_capture*.json" | Sort-Object LastWriteTime -Descending | Select-Object -First 1
   Move-Item $f.FullName "$dir/fplreview_projections.json" -Force
   ```

5. Run `python -m fpl_model.fplreview.clean_fplreview_capture` (part 2 also runs it as its first stage) and check it
   prints the player count, the window and the number of doubtful fixtures.

Recapturing overwrites the raw file (it carries its own `captured_utc`). The cleaner refuses a capture for another
gameweek, one that fails its checks, or one older than a `minutes.csv` that says something else (a hand download made
after it; `--force` replaces it). With no capture it keeps hand-downloaded files that start at the coming gameweek.

```js
const rootEl = document.getElementById('root');
let fiber = rootEl[Object.keys(rootEl).find(k => k.startsWith('__reactContainer'))]; const stack = [fiber]; let props = null, n = 0;
while (stack.length && !props && n < 50000) { const f = stack.pop(); n++; if (f.memoizedProps && f.memoizedProps.originalPlayerData) props = f.memoizedProps; if (f.sibling) stack.push(f.sibling); if (f.child) stack.push(f.child); }
if (!props) throw new Error('originalPlayerData not found: open app.fplreview.com Projections');
const KEEP = ['id','code','web_name','team_short','element_type','now_cost','can_select','projections','fixtures'];
const players = Object.values(props.originalPlayerData).map(p => Object.fromEntries(KEEP.map(k => [k, p[k]])));
const gws = [...new Set(players.flatMap(p => Object.keys(p.fixtures || {})))].map(Number).sort((a,b)=>a-b);
const txt = JSON.stringify({source: 'app.fplreview.com Projections, React prop originalPlayerData', captured_utc: new Date().toISOString(), gameweeks: gws, players});
const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([txt], {type: 'application/json'}));
a.download = 'fplreview_projections_GW' + gws[0] + '_capture.json'; document.body.appendChild(a); a.click(); a.remove();
'saved ' + players.length + ' players, GW' + gws[0] + '-' + gws[gws.length-1] + ', ' + txt.length + ' chars'
```

`originalPlayerData` is FPL Review's own projection; `playerData` beside it carries edits made in the planner (33
fixtures differed on 2026-12-15) and is not used. If FPL Review renames the prop, find the fiber whose props hold a
~700-key object of players with `fixtures`.

## What the capture holds (checked on GW16, 2026-12-15)

707 entries: 692 players (the same IDs and names as the hand-downloaded `minutes.csv`, including FPL Review's
not-in-FPL players at price 99.9) and 15 "Empty" placeholders with negative IDs, dropped. 14 gameweeks ahead.
`fixtures[<gw>]` is a list, one object per fixture (empty in a blank gameweek), with:

| Field | Meaning |
|---|---|
| `xMins` | expected minutes on FPL Review's 95-minute clock (our xMins rescaling, §176-§177, corrects for it) |
| `ava` | chance the player is available (not injured or banned); 575 doubtful and 237 ruled-out fixtures in GW16-25 |
| `min_dist` | `full`, `suboff`, `subon`, `unused`, each `{per, min}`; the four add up to 1 and reproduce `xMins` within 0.03; `unused` includes being unavailable |
| `pk_share` | penalty share while on the pitch (three decimals; written to two, as the page shows) |
| `pts60`, `pts90`, `g90`, `a90`, `cs90`, `dc90`, `bon90`, `xP` | FPL Review's own projection; not used (a possible benchmark beside Solio) |

Every fixture has a `likelihood`, FPL Review's chance it is played in that gameweek: 1 for most, below 1 for a match
it thinks may move into the gameweek (GW17's capture: Man City v Man Utd at 0.06 and Fulham v Liverpool at 0.26 in
GW25-26, and both at under 1 in GW30, where FPL has them). Every fixture is kept with its likelihood (§318, which
replaced §317's scheduled-only filter): `minutes.csv` holds Σ likelihood × xMins per gameweek, the penalty share the
likelihood-weighted mean, and the breakdown each fixture unweighted with a `Likelihood` column. Part 2's fixture slate
(`fixture_slate.csv`) takes the likelihoods from the breakdown; each fixture is forecast as if played and counts at its
likelihood in the gameweek's points. The cleaner prints each possible fixture.

A minutes figure of 81 is never "81 minutes": Hincapie GW16 was 1% full, 4% off at 72', 42% on at 26', 54% unused.
