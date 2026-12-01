# Premier League team form

## Main dataset: league games only

Open **premier_league_team_form.xlsx**, or use **Start.command → option 7**.
The main Excel, CSV and JSON files contain last-3, last-5 and last-10 form,
using only earlier Premier League results from the same season.

There are **16,920 team rows for 8,460 completed matches**, covering 2004–05
through 2026–27. The latest result in this snapshot is November 8, 2026.
There is one row per team before each match. Newest fixtures appear first in
Excel; the CSV and JSON are chronological.

## First-three-games rule

Each team's own league match number resets every season. It is not the league's
matchweek number, so postponements do not change the rule.

| Team's league match | Last 3 | Last 5 | Last 10 |
|---|---|---|---|
| 1, 2 or 3 | Blank | Blank | Blank |
| 4 | Previous 3 games | Previous 3 games | Previous 3 games |
| 5 | Previous 3 games | Previous 4 games | Previous 4 games |
| 6 | Previous 3 games | Previous 5 games | Previous 5 games |
| 11 onward | Previous 3 games | Previous 5 games | Previous 10 games |

All form fields, including Games Used, goals, W/D/L counts and percentages, are
blank for the first three matches. These 1,380 team rows remain in the dataset;
their form is deliberately withheld, not zero. The match identity and team
league-game number stay visible. Form begins **before match four**, using the
first three completed league games.

From match four, a last-5 or last-10 window can be partially filled. **Used / 5**
and **Used / 10** show the real number of earlier games. No preseason, cup,
European or previous-season results fill the gaps.

## Reading the workbook

- **Match Form:** filter Season, Team or League game # to browse pre-match form.
  W = win, D = draw, L = loss; the newest result is on the left.
- **Match Results:** the underlying Premier League scores and source links.
- **Sources:** original source-file URLs, retrieval details and download hashes.

Wins earn 3 points, draws 1 and losses 0. Point share is points divided by
3 × games actually used. It describes recent results; it is not the probability
of winning the next game. GF/GA means goals for/against in the selected window.
The point-share columns use Excel formulas. Other features are calculated
snapshots; editing an underlying score in Excel does not rebuild the histories.

Only earlier London calendar dates enter a form window. The target match's
result, same-day results and later results are excluded. Form resets each season.
Only completed matches are target rows in this historical export.

CSV blanks and JSON nulls represent withheld values. The JSON previous_game_ids
join to source_matches.id, newest first. For the first three matches this list
is empty, although prior_league_games_available can record 0, 1 or 2 as metadata.

## Backup with preseason

**Backup - With Preseason/** preserves the previous Excel, CSV, JSON, guide and
source records. It has last-5 and last-10 form seeded with recorded preseason
games. Use **Start.command → option 8** to open its workbook. This backup's
original README describes the earlier snapshot and its former menu option.
Historical preseason coverage is incomplete, as documented in that snapshot.

## Sources and model status

The league results are the same corrected snapshot used for the previous export:
footballcsv/england, the project's openfootball/football.json cache, and completed
ESPN scoreboard events for the current season. The 66 corrected 2019–20 dates
remain recorded in Sources/date_corrections.json. Exact URLs are in the workbook
and JSON; no new match results were downloaded for this revision.

The separate Comparisons workflow now trains on these exports with the FIFA
ratings. Use Start.command option 9 to run the three experiments, or option 10
to read the saved results. Existing Starter and Advanced models are unchanged.
The FIFA snapshot dates are unverified, so these are exploratory historical tests.
