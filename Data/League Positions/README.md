# League positions before matchday

Open **premier_league_positions.xlsx**, or choose **16** in the project's Start.command menu.

This dataset reconstructs the Premier League table before each match's actual calendar date in **Europe/London**. It contains both teams on one row per fixture. The separate league-position comparison now tests this input with ratings and main form. Original models, earlier comparison scores and betting replays remain separate.

## Coverage

- **8,460 completed matches**, from 2004–05 through the available 2026–27 results.
- 22 complete seasons of 380 matches, plus 100 completed matches in 2026–27.
- Snapshot date: 2026-11-12. Latest completed match: 2026-11-08.
- **8,233 matches with positions**. Positions are intentionally missing for **227 opening-week matches**.
- 2,384 distinct day-start tables, each containing all 20 clubs in that season.

These are calculated historical standings, rather than copies of published daily league tables. They inherit the completed-match results and corrected London dates in your main Team Form dataset. The calculation was checked for look-ahead, scoring totals, ranking, points deductions and selected published historical table totals. Every daily table was not individually compared with a published archive.

## Reading the workbook

**Match Positions** starts with the newest completed fixtures. Filter Season, Home team, Away team or Nominal MW to find a game.

The first columns show each team's position, followed by points, games played, goal difference (GD) and goals scored (GF). `Home rank advantage` is an Excel formula: away position minus home position. For example, home 4th versus away 12th gives +8. A positive number favours the home team's league position. It is not a prediction probability.

**Coverage** lists all seasons and counts. **Points Adjustments** lists the dated deductions and Everton appeal used in the calculation, with source links.

## What information is available before the game?

Only completed Premier League results from **strictly earlier London calendar dates in the same season** enter the table. All games on the same date use exactly the same day-start table. An early kick-off's result never changes the features for a later kick-off that day. Results on earlier dates within the same nominal matchweek are included.

There is **no two-day delay**. The request concerns the **two teams**. Each row includes the cutoff date, latest included result date, snapshot ID and fixture ID so it can be joined to the existing model data.

Each season starts from zero, with all 20 clubs. Championship points, preseason results, cup games and the previous season's table are excluded. Games played are exposed because postponements can leave clubs with different numbers of matches.

## Opening matchweek and rescheduled games

Positions and the rank-advantage formula are blank for nominal matchweek-1 fixtures played during the opening period, before matchweek 2 starts. This blanks the whole opening round even on its Sunday or Monday, when a few other clubs have already played.

Three fixtures originally assigned to round 1 were played after matchweek 2 began: Tottenham–Everton in 2011–12, and Burnley–Manchester United and Manchester City–Aston Villa in 2020–21. They retain meaningful positions from their actual playing date and are marked `Delayed MW1`. This is why there are 227 blank fixtures rather than 230.

Two round-3 Chelsea fixtures were brought forward into the opening period in 2012–13 and 2013–14. They retain positions because they are later-round fixtures, rather than the excluded opening round.

Supporting points and games-played columns still show the real table context for opening fixtures. Use `Position status` or a missing-position indicator when fitting a model; do not replace blank positions with zero. The raw audit snapshots retain calculated shared ranks and alphabetical display order even during the opening period. The model-facing match rows apply the opening-week exclusion.

## Ties and alphabetical order

Teams are ranked by **points, then goal difference, then goals scored**, highest first. If all three are equal, `Home position` and `Away position` use a shared competitive rank, such as 1, 1, 3. This follows the Premier League's explanation of equal positions. `Home tied teams` and `Away tied teams` show the size of that group, including the team itself.

`Home display #` and `Away display #` show the unique 1–20 order after alphabetical sorting within an exact tie. They are supplied for reference. Alphabetical order does not indicate a stronger team and is not used to break a competitive tie. Season-end head-to-head or playoff rules for resolving a consequential final tie are not used for these in-season features.

Rule source: [Premier League, Why are Chelsea top and not Liverpool?](https://www.premierleague.com/en/news/2263305).

## Points deductions as they were known

| Season | Club | Public announcement | Change |
|---|---|---|---:|
| 2009–10 | Portsmouth | 2010-03-17 | −9 |
| 2023–24 | Everton | 2023-11-17 | −10 |
| 2023–24 | Everton | 2024-02-26 | +4 on appeal |
| 2023–24 | Nottingham Forest | 2024-03-18 | −4 |
| 2023–24 | Everton | 2024-04-08 | −2 further |

The announcements were made during those dates. Because the feature represents the start of a calendar day, each change enters the table on the **next date**. The final sanction is never backfilled into earlier dates. Everton's first deduction is therefore initially ten points, then six after appeal, then eight after the second decision. A new season resets those adjustments.

Sources are linked beside each event in the workbook and `Sources/points_adjustments.json`. Portsmouth uses a contemporary reproduction of the Premier League's statement by Sky Sports. Later charges or findings without a published points sanction are not treated as a deduction. Championship-only penalties and financial or transfer penalties are not Premier League points changes. Research notes are retained in `Sources/research.json`.

Historical controls checked include Portsmouth's 2009–10 finish (19 points, 20th), Everton's 2023–24 finish (40 points, 15th), Nottingham Forest's 2023–24 finish (32 points, 17th), and Chelsea/Liverpool's shared first place before 25 September 2021 (13 points, +11 GD, 12 GF). Final-table controls are only verification. They do not feed earlier match features.

Final-table references: [Premier League handbook, 2023–24 table](https://resources.premierleague.pulselive.com/premierleague/document/2025/07/24/99839920-d274-42aa-a2ac-e5612b4f6c61/PL_Handbook_25-26_Digital_24.07.pdf) and [Everton's 2010 annual report, 2009–10 final placings](https://www.toffeeweb.com/club/business/annual_reports/AnnualReport10.pdf).

## Files and reproducibility

- `premier_league_positions.xlsx`: formatted, filterable workbook.
- `premier_league_positions.csv`: one row per match, with both teams and stable fixture IDs. Blanks are empty fields.
- `premier_league_positions.json`: match features, all daily audit tables, coverage, adjustments and final-table checks. Missing values are JSON null.
- `season_coverage.csv`: season counts.
- `Sources/standings_snapshots.csv`: all 47,680 club-day rows used to audit the tables.
- `Sources/normalized_matches.json`: frozen completed fixtures, 20-club season rosters, original source URLs, source manifests and the source export's SHA-256.
- `Sources/raw_rounds/`: original round-labelled files. They supply round labels; corrected dates and completed scores come from the normalized match export.
- `Tools/build_positions.py`: offline CSV/JSON rebuild from the frozen inputs, using standard Python only.
- `Tools/test_positions.py`: validation checks. Run with `python3 Tools/test_positions.py` from this folder.

To rebuild the CSV and JSON: `python3 Tools/build_positions.py`. This reuses the frozen snapshot; it does not download new results or refresh the Excel view. Future updates require refreshed match inputs, season rosters and a review of any new points sanctions.

Result sources are the existing footballcsv/openfootball archives and ESPN completed scoreboards. Original download times, URLs and hashes remain in the input manifest. The oldest archived model dates were already reconciled in the Team Form source before this export; round labels are joined by season and the two teams rather than by the old dates.

The ratings + form + positions comparison is available at Start.command options **17** (run) and **18** (view). See Results/League Position Comparison/ and Documentation/League Position Test Guide.md. The frozen JSON metadata records the model status when the dataset was first created.
