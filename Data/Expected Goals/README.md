# Premier League expected goals

Open **premier_league_xg.xlsx**, or choose **11** in the project's Start.command.

This snapshot contains **4,660 match-level xG records**: all 380 league games
in each season from **2014–15 through 2025–26**, plus 100 completed 2026–27 games.
The latest league result is November 8, 2026; the snapshot cutoff is November 12.
No xG archive was found for the project's 2004–05 through 2013–14 seasons.

## What to open

- **Pre-match xG:** last-3, last-5 and last-10 averages of xG for and against,
  with actual games used and xG difference. This Excel view shows the 9,320
  team-match rows in seasons with xG data. Filter Season and Team.
- **Match xG:** the 4,660 underlying post-match xG observations and source links.
- **Coverage:** all 23 project seasons, including the earlier seasons with no xG.

`premier_league_xg_form.csv` and the JSON include all 16,920 project team-match
rows, retaining missing earlier-season features as blanks/nulls for explicit
joins. `premier_league_match_xg.csv` contains only recorded xG observations.
The JSON fixture_id and previous_game_ids join to league_matches.id and the
existing main form dataset. Each game has two form rows, one for each team.

## The same form rule as your main sheet

Only earlier Premier League games from the same season are considered. Each
team's own first three league games have all xG form values blank. Before game
four, use the first three completed league games. The last-5 and last-10 windows
grow until they contain five and ten games. No preseason or previous-season
matches are used. Newest fixtures appear first in Excel.

xG for means the team's recorded chance creation; xG against is its opponent's
xG. Averages describe previous matches, not a prediction of the target game's
xG. xG difference is average xG for minus average xG against.

Use the actual last N league matches. If a selected match lacks xG, leave the
affected average blank; do not skip backwards to replace it with an older game.
Unknown xG is not zero. Recorded 0.00 xG remains a valid observation.
Different providers are never mixed inside a window. All same-day matches and
the target match's own xG are excluded from its pre-match averages.

The averages are calculated snapshots. The Excel xG-difference columns use
formulas; editing source scores or xG does not rebuild the historical windows.

## Sources and provenance

**2014–15 through 2025–26:** Understat data from the public archive maintained
by OPaheimer/premier-league-predictor. The author documents collection using
understatapi. Understat's live site returned a maintenance page during this
collection, so these are an archived community copy, not a fresh direct pull.
All 4,560 home/away pairings, scores and canonical dates were checked against
the project and Football-Data results. This checks the joins; it does not
independently verify every xG value against the original provider.

Twenty-six archive dates were one day after the verified match dates. Those
records were reconciled only after the unique season/home/away fixture and
exact score matched both result sources. The original source dates remain in
the data, and each reconciliation is listed in Sources/join_review.json.

**2026–27:** Football-Data's HxG/AxG columns. The site does not identify the xG
model in its column definitions. This provider is labeled separately from
Understat. Season resets prevent windows from crossing the provider switch;
their numerical scales should not be assumed interchangeable for model fitting.

Source files, URLs, SHA-256 download hashes and the archive's verified Git blob
hash are retained in Sources/. The archive repository license is included for
attribution; underlying provider data rights are not redefined by this export.

- https://github.com/OPaheimer/premier-league-predictor
- https://understat.com/
- https://www.football-data.co.uk/englandm.php
- https://www.football-data.co.uk/notes.txt

The original xG model versions and first-publication timestamps are unverified.
These are reconstructed historical features, not archived live predictions.
The separate xG test workflow now uses the archived xG export. Start.command
option 13 reruns it; option 14 opens its report. It trains all candidates on the
same 2014-15 through 2023-24 history, then validates on 2024-25 and tests on
2025-26. The different 2026-27 xG provider is excluded. Options 9 and 10 retain
the original ratings/results-form comparison. These remain exploratory tests
because rating and source-publication timestamps are unverified.
