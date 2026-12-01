#!/usr/bin/env python3
"""A small, local Premier League learning project. Read README.md first."""
import argparse
import hashlib
import itertools
import json
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
OUTCOMES = ["Home win", "Draw", "Away win"]
FEATURES = ["Elo difference", "Home recent goals scored", "Home recent goals conceded",
            "Home recent points", "Away recent goals scored", "Away recent goals conceded",
            "Away recent points", "Home history count", "Away history count"]


def season_name(year):
    return f"{year}-{str(year + 1)[-2:]}"


def current_season(day):
    return day.year if day.month >= 7 else day.year - 1


def download(as_of):
    """The only function that accesses the internet. Everything else is local."""
    RAW.mkdir(parents=True, exist_ok=True)
    for year in range(2015, current_season(as_of) + 1):
        season = season_name(year)
        url = f"https://raw.githubusercontent.com/openfootball/football.json/master/{season}/en.1.json"
        print(f"Downloading {season} ...", flush=True)
        with urlopen(url, timeout=30) as response:
            payload = response.read()
        document = json.loads(payload)
        if not isinstance(document, dict) or not (document.get("matches") or document.get("rounds")):
            raise ValueError(f"Unexpected data format for {season}; no file was replaced.")
        (RAW / f"{season}.json").write_bytes(payload)
        metadata = {"url": url, "downloaded_utc": datetime.now(timezone.utc).isoformat(),
                    "sha256": hashlib.sha256(payload).hexdigest()}
        (RAW / f"{season}.source.json").write_text(json.dumps(metadata, indent=2))
    print("Download finished. Next run: ./run.command train")


def load_matches(as_of):
    matches, seen = [], set()
    for path in sorted(RAW.glob("????-??.json")):
        document = json.loads(path.read_text())
        games = document.get("matches")
        if games is None:
            games = [g for r in document.get("rounds", []) for g in r["matches"]]
        for game in games:
            score = game.get("score", {})
            score = score.get("ft") if isinstance(score, dict) else score
            if score is None:
                continue  # An unplayed fixture is never a training example.
            if len(score) != 2 or any(type(g) is not int or g < 0 for g in score):
                raise ValueError(f"Invalid score in {path.name}: {score}")
            day = date.fromisoformat(game["date"])
            if day >= as_of:
                continue  # Conservatively exclude all results on the cutoff day.
            key = (path.stem, game["team1"], game["team2"])
            if key in seen:
                raise ValueError(f"Duplicate fixture: {key}")
            seen.add(key)
            matches.append({"date": day.isoformat(), "season": path.stem,
                            "home": game["team1"], "away": game["team2"], "goals": score})
    if not matches:
        raise ValueError("No completed matches found. Run ./run.command download first.")
    return sorted(matches, key=lambda m: (m["date"], m["home"], m["away"]))


def empty_team():
    return {"elo": 1500.0, "recent": []}


def feature_row(home, away, state):
    """Only previously observed results are in state."""
    h, a = state.get(home, empty_team()), state.get(away, empty_team())
    def recent(team):
        history = team["recent"][-5:]
        # Three fictional league-average games soften very short histories.
        return [(sum(g[i] for g in history) + 3 * prior) / (len(history) + 3)
                for i, prior in enumerate([1.4, 1.4, 1.35])]
    return [(h["elo"] - a["elo"]) / 400, *recent(h), *recent(a),
            len(h["recent"]), len(a["recent"])]


def make_examples(matches):
    state, x, y = {}, [], []
    # Generate every feature on a date BEFORE adding any result from that date.
    for _, group in itertools.groupby(matches, key=lambda m: m["date"]):
        games = list(group)
        changes = defaultdict(float)
        for game in games:
            home, away = game["home"], game["away"]
            x.append(feature_row(home, away, state))
            gh, ga = game["goals"]
            y.append(0 if gh > ga else 1 if gh == ga else 2)
            h = state.setdefault(home, empty_team())
            a = state.setdefault(away, empty_team())
            expected = 1 / (1 + 10 ** ((a["elo"] - h["elo"] - 60) / 400))
            change = 20 * ((1 if gh > ga else 0.5 if gh == ga else 0) - expected)
            changes[home] += change
            changes[away] -= change
        for game in games:
            gh, ga = game["goals"]
            for team, gf, gc in [(game["home"], gh, ga), (game["away"], ga, gh)]:
                state[team]["recent"].append([gf, gc, 3 if gf > gc else 1 if gf == gc else 0])
                state[team]["recent"] = state[team]["recent"][-5:]
        for team, change in changes.items():
            state[team]["elo"] += change
    return x, y, state


def softmax(values):
    import numpy as np
    exp = np.exp(values - values.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def fit_model(kind, x, y, epochs=400):
    """Learn weights using gradient descent. No machine-learning framework needed."""
    import numpy as np
    x, y = np.asarray(x, dtype=float), np.asarray(y)
    if set(y.tolist()) != {0, 1, 2}:
        raise ValueError("Training examples must contain all three outcomes.")
    model = {"kind": kind, "prior": ((np.bincount(y, minlength=3) + 1) / (len(y) + 3)).tolist()}
    if kind == "frequency":
        return model
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-8] = 1
    z = (x - mean) / scale
    sizes = [x.shape[1], 12, 8, 3] if kind == "neural" else [x.shape[1], 3]
    rng = np.random.default_rng(42)
    weights = [rng.normal(0, (2 / (a + b)) ** 0.5, (a, b)) for a, b in zip(sizes, sizes[1:])]
    biases = [np.zeros(b) for b in sizes[1:]]
    target = np.eye(3)[y]
    for _ in range(epochs):
        layers = [z]
        for w, b in zip(weights[:-1], biases[:-1]):
            layers.append(np.tanh(layers[-1] @ w + b))
        probabilities = softmax(layers[-1] @ weights[-1] + biases[-1])
        delta = (probabilities - target) / len(y)
        # Calculate each gradient before changing that layer's weights.
        for layer in range(len(weights) - 1, -1, -1):
            grad_w = layers[layer].T @ delta + 0.003 * weights[layer]
            grad_b = delta.sum(axis=0)
            previous = (delta @ weights[layer].T) * (1 - layers[layer] ** 2)
            weights[layer] -= 0.04 * grad_w
            biases[layer] -= 0.04 * grad_b
            delta = previous
    model.update(mean=mean.tolist(), scale=scale.tolist(),
                 weights=[w.tolist() for w in weights], biases=[b.tolist() for b in biases])
    return model


def probabilities(model, x):
    import numpy as np
    if model["kind"] == "frequency":
        return np.tile(model["prior"], (len(x), 1))
    z = (np.asarray(x) - model["mean"]) / model["scale"]
    for w, b in zip(model["weights"][:-1], model["biases"][:-1]):
        z = np.tanh(z @ np.asarray(w) + b)
    return softmax(z @ np.asarray(model["weights"][-1]) + model["biases"][-1])


def evaluate(model, x, y):
    import numpy as np
    p = probabilities(model, x)
    return {"log_loss": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()),
            "accuracy": float((p.argmax(axis=1) == y).mean()),
            "brier_multiclass": float(((p - np.eye(3)[y]) ** 2).sum(axis=1).mean())}


def train(as_of, epochs=400):
    import numpy as np
    matches = load_matches(as_of)
    x, y, state = make_examples(matches)
    x, y = np.asarray(x), np.asarray(y)
    # Calendar-defined seasons: never treat a partially downloaded season as complete.
    test = season_name(current_season(as_of) - 1)
    validation = season_name(current_season(as_of) - 2)
    seasons = np.array([m["season"] for m in matches])
    for season in (validation, test):
        if sum(seasons == season) != 380:
            raise ValueError(f"Need all 380 results for {season}; found {sum(seasons == season)}. Refresh or check the source.")
    masks = {"train": seasons < validation, "validation": seasons == validation, "test": seasons == test}
    if sum(masks["train"]) < 760:
        raise ValueError("Need at least two earlier seasons for training.")
    fitted, report = {}, {"as_of_exclusive": as_of.isoformat(), "validation_season": validation,
                          "test_season": test, "features": FEATURES,
                          "counts": {k: int(v.sum()) for k, v in masks.items()}, "models": {}}
    for kind in ["frequency", "logistic", "neural"]:
        print(f"Training {kind} ...", flush=True)
        model = fit_model(kind, x[masks["train"]], y[masks["train"]], epochs)
        fitted[kind] = model
        report["models"][kind] = {"validation": evaluate(model, x[masks["validation"]], y[masks["validation"]])}
    selected = min(fitted, key=lambda k: report["models"][k]["validation"]["log_loss"])
    report["selected_using_validation_only"] = selected
    # The test results are observed only AFTER choosing the model.
    for kind, model in fitted.items():
        report["models"][kind]["test"] = evaluate(model, x[masks["test"]], y[masks["test"]])
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "evaluation.json").write_text(json.dumps(report, indent=2))
    lines = ["# Your model comparison", "", f"Validation: {validation}. Final test: {test}.",
             f"Selected using validation log loss: **{selected}**.", "",
             "| Model | Validation log loss | Test log loss | Test accuracy |",
             "|---|---:|---:|---:|"]
    for kind, result in report["models"].items():
        lines.append(f"| {kind} | {result['validation']['log_loss']:.3f} | {result['test']['log_loss']:.3f} | {result['test']['accuracy']:.1%} |")
    lines += ["", "Lower log loss is better. Accuracy alone does not measure probability quality.",
              "Test predictions use earlier results from the test season as they become available; model weights stay frozen.",
              "This is one held-out season, not proof of performance across future seasons.",
              "Models are not calibrated separately. Injuries, lineups, xG, cups and transfers are not included.",
              "", "For future predictions only, the selected architecture is now refitted on all available completed matches."]
    (RESULTS / "READ_RESULTS.md").write_text("\n".join(lines) + "\n")
    bundle = {"model": fit_model(selected, x, y, epochs), "state": state,
              "as_of_exclusive": as_of.isoformat(), "last_result": matches[-1]["date"],
              "latest_season_teams": sorted({m[t] for m in matches if m['season'] == max(seasons) for t in ('home', 'away')})}
    (RESULTS / "model.json").write_text(json.dumps(bundle))
    print("\n" + "\n".join(lines))
    print(f"\nLatest recorded result: {bundle['last_result']}. Refresh data before making current predictions.")


def predict(home, away, day):
    bundle = json.loads((RESULTS / "model.json").read_text())
    if day < date.fromisoformat(bundle["as_of_exclusive"]):
        raise ValueError("Prediction date precedes the training cutoff; this would use future information.")
    if home == away or any(t not in bundle["state"] for t in (home, away)):
        raise ValueError("Choose two different teams from ./run.command teams.")
    print(f"Scenario: {home} vs {away} on {day} (fixture not verified)")
    print(f"Data through {bundle['last_result']}; model {bundle['model']['kind']}.")
    if (day - date.fromisoformat(bundle["last_result"])).days > 14:
        print("CAUTION: data is over 14 days old for this date. Refresh and retrain.")
    row = feature_row(home, away, bundle["state"])
    for label, value in zip(OUTCOMES, probabilities(bundle["model"], [row])[0]):
        print(f"{label:10s} {value:6.1%}")
    print("The date guards against past predictions; this model does not adjust for time until kickoff.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["download", "train", "teams", "predict"])
    parser.add_argument("--as-of", type=date.fromisoformat, default=date.today(), help="Exclusive result cutoff (YYYY-MM-DD)")
    parser.add_argument("--home")
    parser.add_argument("--away")
    parser.add_argument("--date", type=date.fromisoformat)
    args = parser.parse_args()
    try:
        if args.command == "download":
            download(args.as_of)
        elif args.command == "train":
            train(args.as_of)
        elif args.command == "teams":
            bundle = json.loads((RESULTS / "model.json").read_text())
            print("Teams recorded in the latest data season:")
            print("\n".join(bundle["latest_season_teams"]))
        else:
            if not all((args.home, args.away, args.date)):
                parser.error("predict requires --home, --away and --date")
            predict(args.home, args.away, args.date)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"Could not finish: {error}\nSee README.md for setup and commands.\n")


if __name__ == "__main__":
    main()
