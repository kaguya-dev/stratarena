"""Whole missions for the champion of an ``actionrpg`` run, next to every baseline.

    uv run python scripts/check_actionrpg.py RUN_DIR [--situations A B] [--n 10] [--react 0.27]

The search tunes single rooms, each entered with full health. This plays the real thing: five
rooms in a row with health carried over. The first fall costs the only spare key, the next one
the mission (a new hero has no spare key). Seeds come from a held-out stream of their own, so
neither the search nor its validation has seen them. A configuration file instead of RUN_DIR
plays only the baselines, before there is a champion. Prints a Markdown table with the missions
won, 95% Wilson intervals and what they cost.
"""

import argparse
import json
from pathlib import Path

import yaml

from stratarena.examples.actionrpg import SPACE, ActionRpg, Mission
from stratarena.seeding import Stream, derive_seed
from stratarena.stats import wilson
from stratarena.strategy import ParamStrategy

SITUATIONS = "ABCDEGHXYZWL"  # all but F; X, Y, Z, W and L never appear in a search
MISSION_PATH = 7_000_000  # far from the indices the held-out validation of a run uses


def held_out(seed: int, situation: str, n: int) -> list[Mission]:
    path = (MISSION_PATH, ord(situation[0]))
    seeds = [derive_seed(seed, Stream.HOLDOUT, *path, i) % 1_000_000 for i in range(n)]
    return [Mission(situation, s) for s in seeds]


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--situations", nargs="+", default=list(SITUATIONS))
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--react", type=float, default=0.27)
    parser.add_argument("--matches", default="results/actionrpg/missions.jsonl")
    parser.add_argument("--processes", type=int, default=8)
    parser.add_argument(
        "--stream",
        type=float,
        help="add the champion with this part of the controller, which was not searched",
    )
    parser.add_argument("--only", nargs="+", help="strategies to play; default all")
    args = parser.parse_args()

    if args.run.is_dir():
        data = json.loads((args.run / "run.json").read_text(encoding="utf-8"))
        config, numbers = data["config"], data["champion"]["params"]
    else:
        config, numbers = yaml.safe_load(args.run.read_text(encoding="utf-8")), None
    options = {
        **config["problem_options"],
        "mode": "mission",
        "react": args.react,
        "matches": args.matches,
        "processes": args.processes,
    }
    rpg = ActionRpg(**options)
    team = rpg.baselines()
    if numbers:
        team.insert(0, ParamStrategy.from_mapping("champion", SPACE, numbers))
    players = {s.id: rpg for s in team}
    if numbers and args.stream:
        learner = ParamStrategy.from_mapping("champion+memory", SPACE, numbers)
        team.insert(0, learner)
        players[learner.id] = ActionRpg(**options, fixed={"stream": args.stream})
    team = [s for s in team if not args.only or s.id in args.only]
    seed = config["seed"]
    missions = [m for s in args.situations for m in held_out(seed, s, args.n)]
    played = iter(
        rooms for s in team for rooms in players[s.id].play_all([(s, m) for m in missions])
    )

    print(f"| Strategy | {' | '.join(args.situations)} | All | 95% CI | Lives lost | Seconds |")
    print("|---" * (len(args.situations) + 5) + "|")
    for s in team:
        cells, won, lost, time = [], 0, 0.0, 0.0
        for _ in args.situations:
            games = [next(played) for _ in range(args.n)]
            wins = sum(len(g) == 5 and all(r["won"] for r in g) for g in games)
            cells.append(f"{wins}/{args.n}")
            won += wins
            lost += sum(r["lost"] for g in games for r in g)
            time += sum(r["time"] for g in games for r in g)
        low, high = wilson(won, len(missions))
        print(
            f"| {s.id} | {' | '.join(cells)} | {won}/{len(missions)} | {low:.0%} to {high:.0%} "
            f"| {lost / len(missions):.2f} | {time / len(missions):.0f} |"
        )


if __name__ == "__main__":
    main()
