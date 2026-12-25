import json
import os
import stat
from pathlib import Path

import pytest

from stratarena.config import RunConfig
from stratarena.evaluation import Evaluator
from stratarena.examples import make_problem
from stratarena.examples.actionrpg import FIXED, HAND_TUNED, SPACE, ActionRpg, score_rooms
from stratarena.problem import BatchProblem
from stratarena.report import write_run
from stratarena.search import run_search
from stratarena.strategy import CodeStrategy, ParamStrategy

# Stands in for the game: a careful controller (large margin) keeps more health. The first
# call of every process slot drops its last job, like a game that was stopped half way.
FAKE_GAME = """#!/usr/bin/env python3
import json, os, sys
jobs = json.load(open(sys.argv[1]))
marker = sys.argv[0] + ".slot" + sys.argv[3]
if not os.path.exists(marker) and len(jobs) > 1:
    open(marker, "w").close()
    jobs = jobs[:-1]
with open(sys.argv[2], "w") as out:
    for job in jobs:
        lost = 0.9 - job["numbers"].get("margin", 0.0)
        room = {"kind": "fight", "won": lost < 0.8, "done": 0.5, "lost": lost, "time": 60}
        print(json.dumps({"id": job["id"], "rooms": [{**room, "room": 1}] * 5}), file=out)
    out.write('{"id": 0, "roo')
"""


@pytest.fixture
def game(tmp_path: Path) -> str:
    path = tmp_path / "game"
    path.write_text(FAKE_GAME)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


@pytest.fixture
def rpg(tmp_path: Path, game: str) -> ActionRpg:
    return ActionRpg(matches=str(tmp_path / "m.jsonl"), command=game, processes=2)


def hero(id: str, **changes: float) -> ParamStrategy:
    return ParamStrategy.from_mapping(id, SPACE, {**HAND_TUNED, **changes})


def test_instances_are_deterministic_and_cover_all_situations(rpg: ActionRpg) -> None:
    assert rpg.generate_instance(5) == rpg.generate_instance(5)
    assert {rpg.generate_instance(s).situation for s in range(60)} == {"A", "B", "C", "D"}


def test_winning_always_counts_more_than_winning_well() -> None:
    room = {"kind": "arena", "done": 1.0, "time": 120.0}
    narrow = score_rooms([{**room, "won": True, "lost": 3.0}])
    clean = score_rooms([{**room, "won": True, "lost": 0.0, "time": 0.0}])
    close = score_rooms([{**room, "won": False, "lost": 1.0, "done": 0.99}])
    assert close < narrow == 1.0 < clean == pytest.approx(1.6)
    assert score_rooms([]) == 0.0


def test_batches_survive_a_stopped_game_and_are_replayed(rpg: ActionRpg, tmp_path: Path) -> None:
    assert isinstance(rpg, BatchProblem)
    team = [hero("careful", margin=0.9), hero("bold", margin=0.0)]
    scores = Evaluator().scores(rpg, team, range(7))
    assert all(len(v) == 7 for v in scores.values())
    assert min(scores["careful"]) > max(scores["bold"])
    lines = (tmp_path / "m.jsonl").read_text().splitlines()
    assert len(lines) == len({json.dumps(json.loads(x)["job"]) for x in lines}) == 14
    replay = ActionRpg(matches=str(tmp_path / "m.jsonl"), command="/does/not/exist")
    assert Evaluator().scores(replay, team, range(7)) == scores


def test_fixed_controllers_are_named_to_the_game(rpg: ActionRpg) -> None:
    mission = rpg.generate_instance(1)
    jobs = {b.id: rpg._job(b, mission) for b in rpg.baselines()}
    assert jobs["hand-tuned"]["who"] == "brain" and jobs["hand-tuned"]["numbers"]
    assert all(jobs[i]["who"] == who and not jobs[i]["numbers"] for i, who in FIXED.items())


def test_clear_errors(rpg: ActionRpg, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("ACTIONRPG_COMMAND", raising=False)
    without = ActionRpg(matches=str(tmp_path / "none.jsonl"))
    with pytest.raises(RuntimeError, match="ACTIONRPG_COMMAND"):
        without.evaluate(hero("a"), without.generate_instance(0))
    broken = ActionRpg(matches=str(tmp_path / "none.jsonl"), command=os.devnull + "x", tries=1)
    with pytest.raises((RuntimeError, OSError)):
        broken.evaluate(hero("a"), broken.generate_instance(0))
    with pytest.raises(TypeError, match="parametric"):
        rpg.evaluate(CodeStrategy("c", "def f(): ...", "f"), rpg.generate_instance(0))
    with pytest.raises(ValueError, match="unknown mode"):
        make_problem("actionrpg", {"mode": "x"})


def test_a_search_runs_and_reports(rpg: ActionRpg, tmp_path: Path, game: str) -> None:
    config = RunConfig.model_validate(
        {
            "problem": "actionrpg",
            "population": 8,
            "generations": 2,
            "holdout_instances": 4,
            "tracking_instances": 2,
            "baselines_compete": True,
            "arena": {"instances_per_round": 2, "finalists": 2, "bootstrap_samples": 100},
            "hybrid": {"immigrants": 1},
        }
    )
    result = run_search(rpg, config)
    assert isinstance(result.champion, ParamStrategy)
    assert result.champion["margin"] > HAND_TUNED["margin"]
    assert (write_run(result, tmp_path / "run") / "report.md").is_file()


def test_fixed_numbers_reach_the_game_and_get_matches_of_their_own(
    tmp_path: Path, game: str
) -> None:
    file = tmp_path / "m.jsonl"
    for fixed in (None, {"stream": 3.0}):
        rpg = ActionRpg(matches=str(file), command=game, fixed=fixed)
        rpg.evaluate(hero("a"), rpg.generate_instance(1))
    jobs = [json.loads(line)["job"] for line in file.read_text().splitlines()]
    assert [job["numbers"].get("stream") for job in jobs] == [None, 3.0]
