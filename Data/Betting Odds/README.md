# Premier League historical odds

Open **premier_league_odds.xlsx**, or choose **12** in Start.command.

This snapshot covers **8,460 completed league matches**, from 2004–05 through
the 100 recorded 2026–27 games. All fixtures, scores and dates match the current
project dataset. The latest result is November 8, 2026. The CSV and JSON use
the same fixture_id as the form and xG exports.

## What is included

- Bet365 home/draw/away prices recorded before closing, available for all 8,460
  matches in this collection.
- Bet365 closing prices for the 2,760 matches from 2019–20 onward.
- Market-average and Pinnacle pre-closing/closing prices where their source
  columns exist; older BetBrain averages are retained separately in CSV/JSON.
- Original per-season CSV files in Sources/, preserving the other bookmakers
  and statistics rather than silently discarding them.

**Pinnacle quality warning:** Football-Data reports that its Pinnacle prices
are systematically stale from July 23, 2025, for both pre-closing and closing.
These source observations are retained and flagged in CSV/JSON. Do not use
the affected Pinnacle observations as a reliable betting-price benchmark.
The workbook headings mark Pinnacle with an asterisk. Bet365 is the primary
displayed series and is not the subject of that specific provider warning.

The Excel **Odds** sheet shows one row per match, with Bet365 pre-closing odds
first, their overround and estimated probabilities, then closing quotes and
other quote series to the right. **Coverage** shows complete quote counts by
season. Filter Season, Home team or Away team to browse.

## Interpreting the calculations

All odds are decimal prices, including return of the stake.

- Raw inverse price = 1 / decimal odds.
- Overround = (1/home odds + 1/draw odds + 1/away odds) − 1.
- Estimated normalized probability = inverse price / sum of all three inverse
  prices. These three estimates sum to 100%.

This proportional adjustment is one estimate of market probabilities, not
proof of the true chances. Overround is not the bookmaker's realized profit.
Market-average odds are a statistical benchmark, not an executable quote from
one bookmaker. No bet-selection rule, expected profit or staking advice is
generated here.

Only complete triplets of numeric prices above 1 receive derived probabilities
and overround. Missing or invalid values stay blank. No bookmaker or quote time
is silently substituted. The source's original columns remain in the raw CSVs.

## Timing matters

The source calls B365H/B365D/B365A **pre-closing**, not necessarily the first
opening prices. B365CH/B365CD/B365CA are closing prices. Their actual capture
timestamps are not supplied, so available_at_prediction_cutoff_verified is false
for every record. Closing odds must not be used as if they were known at the
start-of-day prediction cutoff used by your current form features.

For a market benchmark, compare on exactly the same eligible fixtures and state
which quote series and time are being used. To simulate placing a bet earlier
in the day, collect prices known to be available at that earlier time. These
files alone do not establish historical executable opportunities or profits.

## Sources and model status

https://www.football-data.co.uk/englandm.php

https://www.football-data.co.uk/notes.txt

All 23 raw season files, source column definitions and SHA-256 hashes are saved.
The source states private-individual use only and restricts commercial or
data-training products using automated bots/scrapers/AI. This export is for
your local private research and grants no new rights. It does not place bets
or access betting accounts. The source warning and usage terms are at:
https://www.football-data.co.uk/data.php

The xG test workflow now scores Bet365 and market-average probability
benchmarks on the same validation/test matches as the learned models. Use
Start.command 13 to rerun, or 14 to read the report. Odds are not supplied as
learned-model features; closing prices are later-information references. There
is no profit or staking simulation. Options 9 and 10 retain the original
ratings/form comparison. The xG dataset is next to this folder in Expected Goals.
