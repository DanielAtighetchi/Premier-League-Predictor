# Premier League FIFA / EA Sports FC ratings

**460 club-season records covering 23 consecutive seasons, 2004–05 through 2026–27.** Each season contains its 20 Premier League clubs, with 45 distinct clubs across the full period.

## Open these files

- **premier_league_fifa_ratings.xlsx**: browse/filter the Ratings sheet in Excel or Numbers. The Seasons sheet lists source URLs, record counts, membership checks and date availability.
- **premier_league_fifa_ratings.csv**: a flat UTF-8 file for Python/data-analysis tools, one row per club-season.
- **premier_league_fifa_ratings.json**: the same ratings, plus dataset metadata, season coverage, name aliases and extracted-table hashes.

The four rating columns are **overall, attack, midfield and defence**. Values are copied as published by the source, without rescaling, estimating missing scores or calculating a new team overall from its players.

## What one row represents

One club in one season, using **one edition-default archive snapshot** from [FIFA Index](https://fifaindex.com/). FIFA 05 maps to the season beginning in 2004; FC 27 maps to the season beginning in 2026. This mapping is a game-edition/season label, not a verified date on which the ratings became available.

For example, the [2004–05 / FIFA 05 table](https://fifaindex.com/leagues/13-england-premier-league-1/fifa05) lists Arsenal 90 overall and Chelsea 87 overall. The [2026–27 / FC 27 table](https://fifaindex.com/leagues/13-england-premier-league-1) is the latest season in this collection. Every season has its exact source URL in the files.

**This is not every squad update within each game edition.** It is one complete team-rating table per season. The source's default archive can reflect changes made after a season started or ended.

## Important date limitation for prediction modelling

The source league pages do **not** supply an exact squad-update date. Checks of sample team-detail pages from FIFA 05, FIFA 16 and FC 27 did not establish those dates either.

Therefore:

- `snapshot_date` is null in JSON and blank in CSV/Excel for all current records.
- `snapshot_date_known` and `prematch_date_verified` are false.
- `snapshot_basis` is `edition_default_archive`.
- `retrieved_date` is **November 12, 2026**. This is when the archive was collected, not when EA originally released the ratings.

Do not use these ratings as if they were known before every historical match. The next data task is to find dated, pre-match snapshots for any leakage-safe backtest. The existing prediction models have not been retrained or changed by this collection.

## Coverage and validation

- All 23 seasons have exactly 20 distinct clubs.
- All season/club keys are unique and all four ratings are integer numbers in the permitted 0–100 range.
- Names such as Spurs/Tottenham Hotspur, Manchester Utd/Manchester United and West Brom/West Bromwich Albion are standardized. The original `team_source_name` is retained.
- Membership for **2015–16 through 2026–27** was independently matched against the existing Premier League result/fixture files: no missing or unexpected clubs in those 12 seasons.
- For **2004–05 through 2014–15**, membership follows the source's Premier League league table; an independent result-file check was not performed.
- The earliest complete comparable numeric archive verified here is **FIFA 05**. Earlier FAQs use star or ten-point team scales. Those were not converted into invented 0–100 ratings or mixed into the four rating columns.

This does not prove no older numerical archive exists elsewhere. It states the verified boundary of this collection. Rating calibration may also change between game editions; a 90 in FIFA 05 should not automatically be interpreted as exactly equivalent to a 90 in a much later edition.

## Columns in CSV / JSON

| Column | Meaning |
|---|---|
| season | Premier League season, e.g. 2015-16 |
| season_start_year | First calendar year of the season |
| game_edition | FIFA or EA Sports FC edition |
| team | Standardized club name |
| team_key | A local stable text identifier derived from the standardized name; not an EA player/team ID |
| team_source_name | Club name exactly as listed in the source table |
| overall / attack / midfield / defence | Published team ratings |
| snapshot_date | Actual squad-update date, currently unknown |
| snapshot_date_known | Whether the update date has been verified |
| snapshot_basis | Which kind of archive snapshot was collected |
| prematch_date_verified | Whether availability before historical matches has been established; currently false |
| source_url | Season's source league table |
| retrieved_date | Collection date |

The latest FC 27 league URL is unversioned and can change with the source website. The saved edition label, values, retrieval date and extracted-table hash preserve what was collected. Some older source URLs use the former word "Premiership".
