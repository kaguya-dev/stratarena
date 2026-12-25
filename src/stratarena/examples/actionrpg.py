"""Controllers for the hero of a headless action-RPG, played by the real game.

The hero crosses four rooms and then meets a boss. A strategy is the parameter vector of a
*tactical controller*: about fourteen times a second it reads what a person would see (its
own health and cooldowns, enemies, warnings on the floor and the time left on them, things
in flight, edges), looks a second ahead along 12 directions to walk or roll, and takes the
least bad one. It learns of a warning only after a human delay of 0.2 to 0.35 s and judges
the moment of the blow with an error of about 0.05 s. The parameters weigh its choices.

The controller and the game run outside Python. This module only writes *jobs*, runs a
command that plays them, and scores the answers:

- the command (option ``command`` or the environment variable ``ACTIONRPG_COMMAND``) is
  called as ``<command> JOBS.json OUT.jsonl SLOT``, with a different ``SLOT`` for every
  process that runs at the same time;
- a job is ``{"id", "who", "numbers", "situation", "seed", "mode", "react"}``. ``who`` is
  ``"brain"`` for the parametric controller or the name of a fixed one; ``react`` is the
  delay in seconds before it learns of a warning (0: none, and no errors of judgement);
- one JSON line comes back per job: ``{"id", "rooms": [{"kind", "won", "done", "lost",
  "time"}, ...]}``: whether the room was won, the share of its enemies (or of the boss's
  health) that was beaten, the health lost as a share of the maximum, and the seconds.

A game engine is not deterministic to the last bit, so every match is appended to
``matches`` and never played twice: with that file a run replays exactly, without the game.
"""

import json
import os
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stratarena.problem import EvalResult
from stratarena.seeding import Stream, make_rng
from stratarena.strategy import ParamSpace, ParamSpec, ParamStrategy, Strategy

SPACE: ParamSpace = (
    ParamSpec("stand", 0.8, 2.2),
    ParamSpec("shy", 0.0, 4.0),
    ParamSpec("margin", 0.0, 0.9),
    ParamSpec("lead", 0.05, 0.4),
    ParamSpec("safe", 0.12, 0.32),
    ParamSpec("wait", 0.0, 1.0),
    ParamSpec("roll", 0.0, 0.5),
    ParamSpec("pull", 0.02, 0.3),
    ParamSpec("crowd", 0.0, 0.5),
    ParamSpec("crowd_far", 1.5, 5.0),
    ParamSpec("leave", 0.0, 1.0),
    ParamSpec("stop", 0.0, 1.0),
    ParamSpec("near", 0.3, 2.0),
    ParamSpec("weak", 0.0, 6.0),
    ParamSpec("far_kind", -4.0, 6.0),
    ParamSpec("big", -4.0, 6.0),
    ParamSpec("dizzy", 0.0, 6.0),
    ParamSpec("helpers", -4.0, 8.0),
    ParamSpec("heal", 0.2, 0.7),
    ParamSpec("whirl", 1.0, 5.0),
    ParamSpec("leap", 1.0, 6.0),
    ParamSpec("leap_out", 0.0, 1.0),
    ParamSpec("ult_hp", 0.1, 1.0),
    ParamSpec("ult_many", 1.0, 8.0),
    ParamSpec("dash", 0.0, 1.0),
    ParamSpec("lane", 0.0, 0.8),
    ParamSpec("wind", 0.0, 1.0),
)

HAND_TUNED: Mapping[str, float] = {
    "stand": 1.4,
    "shy": 0.0,
    "margin": 0.35,
    "lead": 0.16,
    "safe": 0.24,
    "wait": 0.25,
    "roll": 0.12,
    "pull": 0.10,
    "crowd": 0.10,
    "crowd_far": 2.6,
    "leave": 0.45,
    "stop": 0.6,
    "near": 1.0,
    "weak": 2.0,
    "far_kind": 2.0,
    "big": 0.0,
    "dizzy": 3.0,
    "helpers": 3.0,
    "heal": 0.45,
    "whirl": 2.0,
    "leap": 2.0,
    "leap_out": 0.6,
    "ult_hp": 0.5,
    "ult_many": 4.0,
    "dash": 0.2,
    "lane": 0.35,
    "wind": 0.0,
}
"""The first guess, before any search."""

FIXED = {
    "slow-hand": "hand",
    "scripted-expert": "expert",
    "scripted-roller": "roller",
}
"""Baselines that are not parameter vectors: strategy id -> controller of the game."""


@dataclass(frozen=True)
class Mission:
    situation: str
    """A label the game knows: world, difficulty, level and equipment."""
    seed: int


def score_rooms(rooms: Sequence[Mapping[str, Any]]) -> float:
    """Mean over the rooms of a mission: 0 to 0.6 for a lost one, 1 to 1.6 for a won one.

    Lost: 0.6 times the share that was beaten. Won: 1, plus up to 0.5 for health kept, plus
    up to 0.1 for speed. Winning always counts more than winning well.
    """
    if not rooms:
        return 0.0
    total = 0.0
    for r in rooms:
        if r["won"]:
            total += 1.0 + 0.5 * max(0.0, 1.0 - r["lost"]) + 0.1 * max(0.0, 1.0 - r["time"] / 120.0)
        else:
            total += 0.6 * r["done"]
    return total / len(rooms)


class ActionRpg:
    """See the module docstring. Implements ``Problem``, ``HasBaselines``, ``BatchProblem``."""

    name = "actionrpg"

    def __init__(
        self,
        situations: Sequence[str] = ("A", "B", "C", "D"),
        mode: str = "pieces",
        react: float = 0.27,
        matches: str = "results/actionrpg/matches.jsonl",
        command: str | None = None,
        processes: int = 2,
        jobs_per_process: int = 5,
        tries: int = 3,
        fixed: Mapping[str, float] | None = None,
    ) -> None:
        """``mode``: ``pieces`` (each room and the boss with full health) or ``mission``.

        ``fixed``: numbers every parametric controller gets on top of its own, for parts of
        the controller that are not searched.
        """
        if not situations:
            raise ValueError("need at least one situation")
        if mode not in ("pieces", "mission"):
            raise ValueError(f"unknown mode {mode!r}")
        self.situations = tuple(situations)
        self.mode = mode
        self.react = react
        self.matches = Path(matches)
        self.command = command
        self.processes = processes
        self.jobs_per_process = jobs_per_process
        self.tries = tries
        self.fixed = dict(fixed or {})
        self._known: dict[str, dict[str, Any]] | None = None

    # --- What the search needs --------------------------------------------------------

    def param_space(self) -> ParamSpace:
        return SPACE

    def baselines(self) -> list[ParamStrategy]:
        """The fixed controllers, and the parametric one as first written.

        The fixed ones ignore the parameters they carry; those only let them be parents.
        """
        ids = ["hand-tuned", *FIXED]
        return [ParamStrategy.from_mapping(i, SPACE, HAND_TUNED) for i in ids]

    def generate_instance(self, seed: int) -> Mission:
        rng = make_rng(seed, Stream.TRAIN)
        situation = self.situations[int(rng.integers(len(self.situations)))]
        return Mission(situation, int(rng.integers(1, 1_000_000)))

    def evaluate(self, strategy: Strategy, instance: Mission) -> EvalResult:
        rooms = self.play_all([(strategy, instance)])[0]
        return EvalResult(score_rooms(rooms), {"won": float(sum(r["won"] for r in rooms))})

    def evaluate_batch(
        self, strategies: Sequence[Strategy], seeds: Sequence[int]
    ) -> dict[str, list[float]]:
        missions = [self.generate_instance(s) for s in seeds]
        played = self.play_all([(s, m) for s in strategies for m in missions])
        n = len(missions)
        return {
            s.id: [score_rooms(rooms) for rooms in played[i * n : (i + 1) * n]]
            for i, s in enumerate(strategies)
        }

    # --- Playing ----------------------------------------------------------------------

    def _job(self, strategy: Strategy, mission: Mission) -> dict[str, Any]:
        if not isinstance(strategy, ParamStrategy):
            raise TypeError("the controller is parametric; code strategies are not supported")
        who = FIXED.get(strategy.id, "brain")
        return {
            "who": who,
            "numbers": {k: round(v, 5) for k, v in strategy.as_dict().items()} | self.fixed
            if who == "brain"
            else {},
            "situation": mission.situation,
            "seed": mission.seed,
            "mode": self.mode,
            "react": self.react,
        }

    def _load(self) -> dict[str, dict[str, Any]]:
        if self._known is None:
            self._known = {}
            if self.matches.is_file():
                for line in self.matches.read_text(encoding="utf-8").splitlines():
                    entry = json.loads(line)
                    self._known[_key(entry["job"])] = entry["result"]
        return self._known

    def play_all(self, pairs: Sequence[tuple[Strategy, Mission]]) -> list[list[dict[str, Any]]]:
        """The rooms of every match, played now unless they are in ``matches`` already."""
        known = self._load()
        jobs = [self._job(s, m) for s, m in pairs]
        for _ in range(self.tries):
            missing = list({_key(j): j for j in jobs if _key(j) not in known}.values())
            if not missing:
                break
            self._play(missing)
        lost = sum(_key(j) not in known for j in jobs)
        if lost:
            raise RuntimeError(f"{lost} match(es) gave no result after {self.tries} tries")
        return [known[_key(j)]["rooms"] for j in jobs]

    def _play(self, jobs: list[dict[str, Any]]) -> None:
        command = self.command or os.environ.get("ACTIONRPG_COMMAND")
        if not command:
            raise RuntimeError(
                f"{len(jobs)} match(es) are not in {self.matches}: "
                "set ACTIONRPG_COMMAND to a program that plays them"
            )
        n = self.jobs_per_process
        chunks = [jobs[i : i + n] for i in range(0, len(jobs), n)]
        known = self._load()
        self.matches.parent.mkdir(parents=True, exist_ok=True)
        slots = list(range(self.processes))

        def run(chunk: list[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
            slot = slots.pop()
            try:
                return _run_chunk(command, chunk, slot)
            finally:
                slots.append(slot)

        with ThreadPoolExecutor(self.processes) as pool, self.matches.open("a") as log:
            for results in pool.map(run, chunks):
                for job, result in results:
                    known[_key(job)] = result
                    log.write(json.dumps({"job": job, "result": result}, sort_keys=True) + "\n")
                log.flush()


def _key(job: Mapping[str, Any]) -> str:
    return json.dumps(job, sort_keys=True)


def _run_chunk(
    command: str, chunk: list[dict[str, Any]], slot: int
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Play one file of jobs. Whatever is missing from the answer is simply left out."""
    with tempfile.TemporaryDirectory() as tmp:
        jobs, out = Path(tmp) / "jobs.json", Path(tmp) / "out.jsonl"
        jobs.write_text(json.dumps([{**job, "id": i} for i, job in enumerate(chunk)]))
        subprocess.run([command, str(jobs), str(out), str(slot)], check=False)
        found = []
        for line in out.read_text().splitlines() if out.is_file() else []:
            try:
                result = json.loads(line)
            except ValueError:  # the last line of a process that was stopped
                continue
            if result.get("rooms"):
                keep = [
                    {k: r[k] for k in ("kind", "won", "done", "lost", "time")}
                    for r in result["rooms"]
                ]
                found.append((chunk[int(result["id"])], {"rooms": keep}))
        return found
