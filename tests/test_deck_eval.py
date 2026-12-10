"""Tests of the Phase 5 deck evaluation and tuning harness (`apps.eval.deck_eval`).

The selection logic is tested as pure functions on fake objective tables. The
commands run end to end on a tiny synthetic world: the M3.1 fixture catalog, a
handful of synthetic users and copies of the E004 / E005 records in tmp.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml  # type: ignore[import-untyped]

from apps.eval import deck_eval
from apps.eval.deck_eval import Score
from apps.eval.evaluate import clean_nan
from apps.eval.seed_lists import replace_block
from apps.eval.simulator import SimUser
from apps.features.build import build, write_outputs
from apps.recsys.deck.discovery import DiscoverySource
from apps.recsys.items import ItemIndex
from apps.recsys.policy import Action, Policy

REPO = Path(__file__).resolve().parent.parent
FIX = Path(__file__).parent / "fixtures" / "M3.1"
TABLES = (
    "movies",
    "movie_genres",
    "movie_keywords",
    "movie_cast",
    "movie_crew",
    "movie_countries",
    "movie_collection",
)
DOCS = {"E004_history.md": "E004", "E005_discovery.md": "E005"}
E006_DOC = "E006_mixer.md"
E007_DOC = "E007_ratings.md"
E006_BLOCKS = ("BAR:E006", "METRICS:E006", "VERDICT:E006", "EXAMPLES:E006")
DAY = 86_400
TS_2006 = 1_136_073_600
TS_2012 = 1_325_376_000
N_USERS = 20
MIN_RATINGS = 8


# ---- pure selection logic ------------------------------------------------------


def _s(obj: float, ok: bool = True, tb: float = 0.0) -> Score:
    return Score(obj, ok, tb)


def test_pick_best_takes_the_highest_feasible_objective() -> None:
    scores = [_s(1.0), _s(5.0, ok=False), _s(3.0), _s(2.0)]
    assert deck_eval.pick_best(scores, tol=0.01) == 2


def test_pick_best_none_feasible_or_nan_gives_none() -> None:
    assert deck_eval.pick_best([], 0.01) is None
    assert deck_eval.pick_best([_s(1.0, ok=False), _s(2.0, ok=False)], 0.01) is None
    assert deck_eval.pick_best([_s(float("nan"))], 0.01) is None


def test_pick_best_ties_go_to_the_higher_tiebreak_then_the_earlier_index() -> None:
    # 3.00 and 3.005 tie within 0.01; the higher tiebreak wins.
    scores = [_s(3.0, tb=0.1), _s(3.005, tb=0.4), _s(2.0, tb=9.0)]
    assert deck_eval.pick_best(scores, 0.01) == 1
    # equal tiebreaks: the earlier one wins even when its objective is lower
    scores = [_s(3.0, tb=0.2), _s(3.005, tb=0.2)]
    assert deck_eval.pick_best(scores, 0.01) == 0
    # outside the tolerance the objective decides
    scores = [_s(3.0, tb=0.9), _s(3.02, tb=0.1)]
    assert deck_eval.pick_best(scores, 0.01) == 1
    # a NaN tiebreak counts as the lowest
    scores = [_s(3.0, tb=float("nan")), _s(3.0, tb=0.0)]
    assert deck_eval.pick_best(scores, 0.01) == 1
    # an infeasible near-tie never wins on its tiebreak
    scores = [_s(3.0, tb=0.0), _s(3.0, ok=False, tb=9.0)]
    assert deck_eval.pick_best(scores, 0.01) == 0


def test_select_with_beat_needs_a_strict_improvement() -> None:
    table = {0.0: _s(1.0), 1.0: _s(2.0), 2.0: _s(2.0), 3.0: _s(9.0, ok=False)}
    configs = [{"v": v} for v in table]

    def score(c: Mapping[str, Any]) -> Score:
        return table[c["v"]]

    assert deck_eval.select(configs, score, 0.01) == 1  # earlier of the tie
    assert deck_eval.select(configs, score, 0.01, beat=_s(2.0)) is None
    assert deck_eval.select(configs, score, 0.01, beat=_s(1.5)) == 1
    # an infeasible incumbent is beaten by any feasible config
    assert deck_eval.select(configs, score, 0.01, beat=_s(100.0, ok=False)) == 1


def test_widen_is_sorted_deduplicated_and_rounded() -> None:
    assert deck_eval.widen(0.2) == [0.0, 0.1, 0.2, 0.3, 0.4, 0.6]
    assert deck_eval.widen(0.0) == [0.0]
    assert deck_eval.widen(0.124) == [0.0, 0.062, 0.124, 0.186, 0.248, 0.372]


def _objective_table(
    table: Mapping[tuple[float, float], Score],
) -> tuple[Any, list[tuple[float, float]]]:
    calls: list[tuple[float, float]] = []

    def score(c: Mapping[str, Any]) -> Score:
        key = (float(c["a"]), float(c["b"]))
        calls.append(key)
        return table.get(key, _s(0.0))

    return score, calls


def test_coordinate_ascent_first_pass_respects_feasibility_and_ties() -> None:
    table = {
        # coordinate a, with b = 0: the best objective (9) is infeasible
        (0.0, 0.0): _s(1.0),
        (1.0, 0.0): _s(9.0, ok=False),
        (2.0, 0.0): _s(4.0, tb=0.1),
        (3.0, 0.0): _s(
            4.005, tb=0.5
        ),  # ties with a=2 on the objective, higher tiebreak
        # coordinate b, with a = 3
        (3.0, 1.0): _s(4.5),
        (3.0, 2.0): _s(4.5),  # same objective and tiebreak: the earlier grid value wins
    }
    score, _ = _objective_table(table)
    out = deck_eval.coordinate_ascent(
        {"a": 0.0, "b": 0.0},
        {"a": [0.0, 1.0, 2.0, 3.0], "b": [0.0, 1.0, 2.0]},
        score,
        tol=0.01,
    )
    assert out == {"a": 3.0, "b": 1.0}


def test_coordinate_ascent_keeps_the_value_when_nothing_is_feasible() -> None:
    score, _ = _objective_table(
        {(1.0, 0.0): _s(5.0, ok=False), (2.0, 0.0): _s(6.0, ok=False)}
    )
    out = deck_eval.coordinate_ascent(
        {"a": 1.0, "b": 0.0}, {"a": [1.0, 2.0], "b": [0.0]}, score, tol=0.01
    )
    assert out == {"a": 1.0, "b": 0.0}


def test_coordinate_ascent_extra_pass_keeps_only_strict_improvements() -> None:
    table = {
        (0.2, 0.0): _s(4.0),
        (0.1, 0.0): _s(4.0),  # equal: not an improvement
        (0.4, 0.0): _s(4.5),  # strictly better
        (0.6, 0.0): _s(9.0, ok=False),  # better but infeasible
        (0.0, 0.0): _s(1.0),
    }
    score, _ = _objective_table(table)
    out = deck_eval.coordinate_ascent(
        {"a": 0.2, "b": 0.0}, {"a": [0.2], "b": [0.0]}, score, 0.01, widen_grids=True
    )
    assert out == {"a": 0.4, "b": 0.0}
    # nothing strictly better: the incumbent stays
    score2, _ = _objective_table({(0.2, 0.0): _s(4.0), (0.4, 0.0): _s(3.0)})
    same = deck_eval.coordinate_ascent(
        {"a": 0.2, "b": 0.0}, {"a": [0.2], "b": [0.0]}, score2, 0.01, widen_grids=True
    )
    assert same == {"a": 0.2, "b": 0.0}


def test_choose_beta_uses_the_floor_on_mainstream_recall() -> None:
    betas = [0.25, 0.5, 0.75]
    # beta 0.75 has the best niche tail but hurts the mainstream cohort
    assert deck_eval.choose_beta(betas, [0.1, 0.3, 0.9], [0.05, 0.05, 0.01], 0.04) == 1
    # ties go to the earlier beta
    assert deck_eval.choose_beta(betas, [0.3, 0.3, 0.1], [0.05, 0.05, 0.05], 0.04) == 0
    # none feasible, or a NaN floor
    assert deck_eval.choose_beta(betas, [0.1, 0.2, 0.3], [0.0, 0.0, 0.0], 0.04) is None
    assert (
        deck_eval.choose_beta(betas, [0.1, 0.2, 0.3], [0.1, 0.1, 0.1], float("nan"))
        is None
    )


def test_chunks_are_contiguous_and_cover_everything() -> None:
    for n, parts in [(10, 3), (3, 8), (1, 4), (17, 4)]:
        spans = deck_eval._chunks(n, parts)
        assert spans[0][0] == 0 and spans[-1][1] == n
        assert all(a < b for a, b in spans)
        assert all(x[1] == y[0] for x, y in zip(spans, spans[1:], strict=False))
    assert deck_eval._chunks(0, 4) == []


def test_tune_params_validation() -> None:
    cfg = yaml.safe_load((REPO / "params.yaml").read_text())["deck_tune"]
    p = deck_eval.TuneParams.from_cfg(cfg)
    assert p.jobs == 4 and p.min_coverage == 0.05 and p.extra_round
    assert p.history["w_sim"][0] == 0.0 and p.beta[-1] == 1.0
    assert p.superstar_threshold == 5.0
    assert p.w_superstar == (1.0, 1.5, 2.0, 3.0) and p.w_meh == (0.0, 0.1, 0.25)
    off = deck_eval.TuneParams.from_cfg({**cfg, "superstar_threshold": None})
    assert off.superstar_threshold is None
    for mutate in (
        lambda c: c.update(jobs=0),
        lambda c: c["history"].update(w_sim=[]),
        lambda c: c["history"].update(w_era=[-0.1]),
        lambda c: c["niche"].update(beta=[1.5]),
        lambda c: c["discovery"].pop("alpha"),
        lambda c: c["ratings"].update(w_meh=[]),
        lambda c: c["ratings"].update(w_superstar=[-1.0]),
        lambda c: c.pop("ratings"),
        lambda c: c.update(superstar_threshold=0.0),
        lambda c: c.update(superstar_threshold="5"),
    ):
        bad = json.loads(json.dumps(cfg))
        mutate(bad)
        with pytest.raises((ValueError, KeyError)):
            deck_eval.TuneParams.from_cfg(bad)


def _cis(*pairs: tuple[float, float]) -> list[tuple[float, float]]:
    return list(pairs)


def test_choose_ratings_keeps_the_prior_on_a_tie_or_overlapping_cis() -> None:
    scores = [_s(0.050), _s(0.050), _s(0.052)]
    cis = _cis((0.040, 0.060), (0.041, 0.059), (0.042, 0.062))  # all overlap
    assert deck_eval.choose_ratings(scores, cis, 0, 0.0005) == 0
    assert deck_eval.choose_ratings(scores, cis, 1, 0.0005) == 1


def test_choose_ratings_replaces_the_prior_only_when_clearly_beaten() -> None:
    scores = [_s(0.050), _s(0.070), _s(0.060)]
    cis = _cis((0.045, 0.055), (0.0551, 0.085), (0.0549, 0.065))
    # config 1's CI low is above the prior's CI high; config 2's is just below it
    assert deck_eval.choose_ratings(scores, cis, 0, 0.0005) == 1
    # the margin is strict: CI low equal to the prior's CI high is not enough
    cis_eq = _cis((0.045, 0.055), (0.055, 0.085), (0.0549, 0.065))
    assert deck_eval.choose_ratings(scores, cis_eq, 0, 0.0005) == 0


def test_choose_ratings_takes_the_best_of_several_clear_winners() -> None:
    scores = [_s(0.040), _s(0.060), _s(0.070), _s(0.0702, tb=0.5), _s(0.0702, tb=0.1)]
    cis = _cis(
        (0.035, 0.045), (0.050, 0.070), (0.055, 0.085), (0.056, 0.084), (0.056, 0.084)
    )
    # 2, 3 and 4 tie within tol of the best; the higher tiebreak (3) wins
    assert deck_eval.choose_ratings(scores, cis, 0, 0.0005) == 3


def test_choose_ratings_respects_the_coverage_floor_and_nan() -> None:
    scores = [_s(0.040), _s(0.090, ok=False), _s(0.060)]
    cis = _cis((0.035, 0.045), (0.080, 0.100), (0.050, 0.070))
    assert deck_eval.choose_ratings(scores, cis, 0, 0.0005) == 2  # 1 is infeasible
    only_bad = [_s(0.040), _s(0.090, ok=False)]
    assert deck_eval.choose_ratings(only_bad, cis[:2], 0, 0.0005) == 0
    nan = float("nan")
    assert deck_eval.choose_ratings(scores, _cis((nan, nan), *cis[1:]), 0, 0.0005) == 0
    assert (
        deck_eval.choose_ratings([_s(nan), _s(0.1)], _cis((0, 0.1), (nan, nan)), 0, 0)
        == 0
    )


def test_ratings_configs_add_the_prior_and_as_before_once() -> None:
    cfg = yaml.safe_load((REPO / "params.yaml").read_text())["deck_tune"]
    tp = deck_eval.TuneParams.from_cfg(cfg)
    prior = {"w_superstar": 2.0, "w_meh": 0.1}
    full = deck_eval.ratings_configs(tp, prior)
    assert len(full) == 4 * 3 and prior in full and deck_eval.BEFORE in full
    small = replace(tp, w_superstar=(1.5,), w_meh=(0.25,))
    configs = deck_eval.ratings_configs(small, prior)
    assert configs == [
        {"w_superstar": 1.5, "w_meh": 0.25},
        prior,
        {"w_superstar": 1.0, "w_meh": 0.0},
    ]


def _rstat(mean: float, lo: float, hi: float) -> dict[str, float]:
    return {"mean": mean, "ci_low": lo, "ci_high": hi}


def _ratings_result(chosen: dict[str, float]) -> dict[str, Any]:
    def row(a: float, b: float, role: str, st: dict[str, float], beats: bool) -> dict:
        return {
            "w_superstar": a,
            "w_meh": b,
            "role": role,
            "recall_at_k": st,
            "hit_rate_at_k": 0.5,
            "tail_recall_at_k": 0.01,
            "coverage_ranking": 0.06,
            "feasible": True,
            "beats_prior": beats,
        }

    rows = [
        row(1.0, 0.0, "as before", _rstat(0.060, 0.050, 0.070), False),
        row(2.0, 0.1, "owner prior", _rstat(0.065, 0.055, 0.075), False),
        row(3.0, 0.25, "", _rstat(0.090, 0.080, 0.100), True),
    ]
    meta = {
        "n_users_tune": 10,
        "n_users_sampled": 20,
        "variant": "ml-test",
        "rounds": 2,
        "seed": 1,
    }
    return {
        "meta": meta,
        "discovery": {"chosen": {"w_pop": 0.3, "alpha": 0.5}},
        "ratings": {
            "prior": {"w_superstar": 2.0, "w_meh": 0.1},
            "min_coverage": 0.05,
            "superstar_threshold": 5.0,
            "chosen": chosen,
            "chosen_is_prior": chosen == {"w_superstar": 2.0, "w_meh": 0.1},
            "rows": rows,
            "n_configs": 3,
        },
    }


def test_ratings_table_and_block_render() -> None:
    res = _ratings_result({"w_superstar": 3.0, "w_meh": 0.25})
    table = deck_eval.ratings_tuning_table(res["ratings"], 20)
    lines = table.splitlines()
    assert len(lines) == 2 + 3
    assert "recall@20 [95% CI]" in lines[0]
    assert "as before" in lines[2] and "0.0600 [0.0500, 0.0700]" in lines[2]
    assert "owner prior" in lines[3] and "reference" in lines[3]
    assert lines[4].endswith("| chosen |") and "| yes |" in lines[4]
    assert sum("chosen" in ln for ln in lines) == 1

    block = deck_eval.ratings_block(res, 20)
    assert "rating >= 5 is labelled Superstar" in block
    assert (
        "Chosen: w_superstar = 3, w_meh = 0.25 (owner prior replaced; 3 configs"
        in block
    )
    assert "w_pop = 0.3, alpha = 0.5" in block
    assert "tuned on MovieLens (research licence)" in block
    kept = deck_eval.ratings_block(
        _ratings_result({"w_superstar": 2.0, "w_meh": 0.1}), 20
    )
    assert "owner prior kept" in kept


def test_yaml_snippet_carries_the_chosen_rating_weights() -> None:
    res = _ratings_result({"w_superstar": 3.0, "w_meh": 0.25})
    res["history"] = {"chosen": {c: 0.1 for c in deck_eval.HISTORY_COORDS}}
    res["discovery"]["chosen"].update(max_k=8, likes_per_interest=3)
    res["niche"] = {"chosen_beta": None}
    deck = yaml.safe_load(deck_eval.yaml_snippet(res))["deck"]
    assert deck["profile"] == {
        "max_k": 8,
        "likes_per_interest": 3,
        "w_superstar": 3.0,
        "w_meh": 0.25,
    }


# ---- synthetic world -----------------------------------------------------------


@dataclass(frozen=True)
class World:
    root: Path
    params: Path
    interactions: Path
    curated: Path
    features: Path
    docs: Path


def _interactions() -> pd.DataFrame:
    """Synthetic users over the 12 fixture films (movie_id is the TMDB id)."""
    rng = np.random.default_rng(0)
    scale = [1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
    dated = list(range(1, 11))  # film 11 has no date, 12 is out in 2010
    rows: list[tuple[int, int, float, int]] = []
    for uid in range(1, N_USERS + 1):
        base = TS_2006 if uid % 2 else TS_2012
        pool = dated if uid % 2 else [*dated, 12]
        films = rng.permutation(pool)[:9].tolist()
        for i, film in enumerate(films):
            rows.append(
                (uid, film, float(rng.choice(scale)), base + uid * DAY + i * DAY)
            )
    return pd.DataFrame(rows, columns=["user_id", "movie_id", "rating", "timestamp"])


def _make_world(root: Path) -> World:
    curated, features, docs = root / "curated", root / "features", root / "docs"
    for d in (curated, features, docs):
        d.mkdir()
    tables = {t: pd.read_csv(FIX / f"{t}.csv") for t in TABLES}
    for name, df in tables.items():
        df.to_parquet(curated / f"{name}.parquet", index=False)
    ids = np.sort(tables["movies"]["movie_id"].to_numpy(dtype=np.int64))
    pd.DataFrame({"movie_id": ids, "catalog_version": "vtest"}).to_parquet(
        curated / "catalog.parquet", index=False
    )
    fparams = json.loads((FIX / "params.json").read_text())
    payload, manifest = build(ids, tables, fparams, "vtest")
    write_outputs(features, payload, manifest)

    for name, marker in DOCS.items():
        text = (REPO / "docs" / "experiments" / name).read_text()
        for block in ("TUNING", "BAR", "METRICS"):
            text = replace_block(text, f"{block}:{marker}", "pending")
        (docs / name).write_text(text, encoding="utf-8")
    text = (REPO / "docs" / "experiments" / E006_DOC).read_text()
    for marker in E006_BLOCKS:
        text = replace_block(text, marker, "pending")
    (docs / E006_DOC).write_text(text, encoding="utf-8")
    text = replace_block(
        (REPO / "docs" / "experiments" / E007_DOC).read_text(), "TUNING:E007", "pending"
    )
    (docs / E007_DOC).write_text(text, encoding="utf-8")

    cfg = yaml.safe_load((REPO / "params.yaml").read_text())
    cfg["features"]["weights"] = fparams["weights"]
    cfg["eval"].update(
        n_users=15,
        n_boot=50,
        deck_rounds=2,
        batch_size=3,
        k=5,
        min_ratings=MIN_RATINGS,
    )
    cfg["deck"]["batch_size"] = 3
    cfg["deck_tune"] = {
        "jobs": 1,
        "history": {
            "w_sim": [0.0, 0.3],
            "w_coll": [0.0, 0.3],
            "w_people": [0.0, 0.2],
            "w_era": [0.0, 0.1],
            "min_coverage_ratio": 0.0,
        },
        "discovery": {"w_pop": [0.0, 0.1], "alpha": [0.5, 1.0], "min_coverage": 0.0},
        "niche": {"beta": [0.25, 0.5]},
        "ratings": {"w_superstar": [1.0, 3.0], "w_meh": [0.0, 0.25]},
        "superstar_threshold": 5.0,
        "compare": {"low_w_pop": 0.02},
        "extra_round": True,
    }
    params = root / "params.yaml"
    params.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    interactions = root / "interactions.parquet"
    _interactions().to_parquet(interactions, index=False)
    return World(root, params, interactions, curated, features, docs)


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> World:
    return _make_world(tmp_path_factory.mktemp("deck_eval"))


@pytest.fixture(scope="module")
def ctx(world: World) -> deck_eval.DeckContext:
    return deck_eval.build_context(
        world.params, world.interactions, world.curated, world.features
    )


def test_context_labels_five_star_ratings_as_superstar(
    world: World, ctx: deck_eval.DeckContext
) -> None:
    assert ctx.params.superstar_threshold == 5.0
    assert ctx.tune_params.superstar_threshold == 5.0
    labels = {
        (u.user_id, m): u.label(m) for u in ctx.users for m in u.pre
    }  # pre-cutoff films
    fives = [(u.user_id, m) for u in ctx.users for m, r in u.pre.items() if r >= 5.0]
    assert fives and all(labels[k] is Action.SUPERSTAR for k in fives)
    # with the threshold off the same ratings are plain likes, and the usable
    # users do not change (the label alone never drops a user)
    cfg = yaml.safe_load(world.params.read_text())
    cfg["deck_tune"]["superstar_threshold"] = None
    off_params = world.root / "params_off.yaml"
    off_params.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    off = deck_eval.build_context(
        off_params, world.interactions, world.curated, world.features
    )
    assert off.params.superstar_threshold is None
    assert [u.user_id for u in off.users] == [u.user_id for u in ctx.users]
    assert all(off.users[0].label(m) is not Action.SUPERSTAR for m in off.users[0].pre)
    off_fives = [
        (u.user_id, m) for u in off.users for m, r in u.pre.items() if r >= 5.0
    ]
    assert off_fives == fives
    assert all(
        u.label(m) is Action.LIKE
        for u in off.users
        for m, r in u.pre.items()
        if r >= 5.0
    )


def test_the_evaluate_stage_params_never_set_the_threshold() -> None:
    cfg = yaml.safe_load((REPO / "params.yaml").read_text())
    ev = deck_eval.EvalParams.from_cfg(cfg["eval"])
    assert ev.superstar_threshold is None and ev.sim.superstar_threshold is None


def _cli(w: World, command: str, out: Path, docs: Path, *extra: str) -> int:
    return deck_eval.main(
        [
            command,
            "--params", str(w.params),
            "--interactions", str(w.interactions),
            "--curated-dir", str(w.curated),
            "--features-dir", str(w.features),
            "--docs-dir", str(docs),
            "--out", str(out),
            *extra,
        ]
    )  # fmt: skip


def _copy_docs(w: World, name: str) -> Path:
    docs = w.root / name
    shutil.copytree(w.docs, docs)
    return docs


def _block(text: str, marker: str) -> str:
    m = re.search(
        rf"<!-- {re.escape(marker)} -->(.*?)<!-- /{re.escape(marker)} -->",
        text,
        re.DOTALL,
    )
    assert m is not None
    return m.group(1)


def _strip(text: str) -> str:
    return re.sub(r"<!-- (\w+:E00\d) -->.*?<!-- /\1 -->", "", text, flags=re.DOTALL)


def _record_runs(monkeypatch: pytest.MonkeyPatch) -> list[list[int]]:
    """Wrap `deck_eval.run` and log the user ids of every call."""
    seen: list[list[int]] = []
    original = deck_eval.run

    def wrapper(
        ctx: deck_eval.DeckContext,
        policies: Mapping[str, Policy],
        users: Sequence[SimUser],
        modes: Sequence[str] = deck_eval.MODES,
    ) -> dict[str, Any]:
        seen.append([u.user_id for u in users])
        return original(ctx, policies, users, modes)

    monkeypatch.setattr(deck_eval, "run", wrapper)
    return seen


# ---- context and policies --------------------------------------------------------


def test_context_split_is_disjoint_and_cohorts_cover_the_sample(
    ctx: deck_eval.DeckContext,
) -> None:
    tune = {u.user_id for u in ctx.tune}
    report = {u.user_id for u in ctx.report}
    assert tune and report and not tune & report
    assert tune | report == {u.user_id for u in ctx.users}
    assert set(ctx.label_of) == tune | report
    assert set(ctx.label_of.values()) <= {"mainstream", "middle", "niche"}


def test_build_policy_names_and_niche_switch(ctx: deck_eval.DeckContext) -> None:
    assert set(deck_eval.POLICY_BUILDERS) == set(deck_eval.REPORT_POLICIES)
    for name in deck_eval.REPORT_POLICIES:
        assert deck_eval.build_policy(name, ctx, ctx.deck_cfg).name == name
    with pytest.raises(ValueError, match="unknown deck policy"):
        deck_eval.build_policy("nope", ctx, ctx.deck_cfg)

    def source(name: str, cfg: Mapping[str, Any]) -> DiscoverySource:
        p = deck_eval.build_policy(name, ctx, cfg)
        assert isinstance(p, DiscoverySource)
        return p

    # `discovery` stays niche-off even when params.yaml turns the weighting on
    on = {**ctx.deck_cfg, "niche": {**ctx.deck_cfg["niche"], "enabled": True}}
    assert not source("discovery", on).niche.enabled
    assert not source("discovery-lowpop", on).niche.enabled
    assert source("discovery-niche", ctx.deck_cfg).niche.enabled
    low = source("discovery-lowpop", ctx.deck_cfg)
    assert low.params.w_pop == ctx.tune_params.low_w_pop
    assert (
        source("discovery", ctx.deck_cfg).params.w_pop
        == ctx.deck_cfg["discovery"]["w_pop"]
    )


def test_jobs_two_gives_the_same_summary_as_jobs_one(
    ctx: deck_eval.DeckContext,
) -> None:
    names = [
        "popularity",
        "knn-tfidf",
        "history",
        "discovery-niche",
        "explore",
        "deck-fixed",
        "deck-v1",
    ]
    policies = {n: deck_eval.build_policy(n, ctx, ctx.deck_cfg) for n in names}
    one = deck_eval.run(replace(ctx, jobs=1), policies, ctx.users)
    two = deck_eval.run(replace(ctx, jobs=2), policies, ctx.users)
    three = deck_eval.run(replace(ctx, jobs=3), policies, ctx.tune, ("ranking",))
    assert json.dumps(clean_nan(one), sort_keys=True) == json.dumps(
        clean_nan(two), sort_keys=True
    )
    assert set(one) == set(names)
    assert one["history"]["n_users"] == len(ctx.users)
    assert set(one["history"]["cohorts"]) == {"mainstream", "middle", "niche"}
    assert three["history"]["session"] == {}
    assert three["history"]["n_users"] == len(ctx.tune)


# ---- tune ----------------------------------------------------------------------


def test_tune_only_evaluates_tune_users_and_writes_everything(
    world: World, ctx: deck_eval.DeckContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _record_runs(monkeypatch)
    docs = _copy_docs(world, "docs_tune")
    out = world.root / "deck_tuning.json"
    assert _cli(world, "tune", out, docs) == 0
    tune_ids = {u.user_id for u in ctx.tune}
    report_ids = {u.user_id for u in ctx.report}
    assert len(seen) > 8
    for ids in seen:
        assert set(ids) <= tune_ids
        assert not set(ids) & report_ids

    res = json.loads(out.read_text())
    meta = res["meta"]
    assert meta["split"] == "tune"
    assert meta["n_users_evaluated"] == len(ctx.tune)
    assert meta["licence"] == "derived from MovieLens (research use only)"
    assert "tuned on MovieLens" in meta["note"]
    assert set(res["baselines"]) == {"popularity", "knn-tfidf"}
    for b in res["baselines"].values():
        assert b["session"] and b["ranking"] and "cohorts" in b

    hist, disc, niche = res["history"], res["discovery"], res["niche"]
    grids = meta["deck_tune"]["history"]
    for coord in deck_eval.HISTORY_COORDS:
        assert hist["chosen"][coord] >= 0.0
    assert hist["trials"][0]["stage"] == "params.yaml"
    assert hist["trials"][0]["config"] == hist["start"]
    first_pass = [t for t in hist["trials"] if t["stage"] == "pass 1"]
    assert first_pass and all(
        t["config"][c] in grids[c] or t["config"][c] == hist["start"][c]
        for t in first_pass
        for c in grids
    )
    assert any(t["stage"] == "extra" for t in hist["trials"]) or all(
        v == 0.0 for v in hist["chosen"].values()
    )
    keys = [json.dumps(t["config"], sort_keys=True) for t in hist["trials"]]
    assert len(keys) == len(set(keys))  # every config evaluated once
    assert hist["chosen_feasible"] is True
    best_feasible = max(t["objective"] for t in hist["trials"] if t["feasible"])
    assert hist["chosen_objective"] <= best_feasible + 1e-9

    stages = {t["stage"] for t in disc["trials"]}
    assert {"params.yaml", "grid", "extra: w_pop x alpha", "extra: profile"} <= stages
    assert disc["chosen"]["max_k"] in (3, 5, 8)
    assert disc["chosen"]["likes_per_interest"] in (3, 5, 10)
    assert [r["beta"] for r in niche["rows"]] == [0.25, 0.5]
    assert niche["off"]["beta"] is None
    assert niche["chosen_beta"] in (None, 0.25, 0.5)
    rat = res["ratings"]
    assert rat["prior"] == {
        "w_superstar": float(ctx.deck_cfg["profile"]["w_superstar"]),
        "w_meh": float(ctx.deck_cfg["profile"]["w_meh"]),
    }
    pairs = {(r["w_superstar"], r["w_meh"]) for r in rat["rows"]}
    assert {(1.0, 0.0), (1.0, 0.25), (3.0, 0.0), (3.0, 0.25), (2.0, 0.1)} == pairs
    assert sum(r["role"] == "owner prior" for r in rat["rows"]) == 1
    assert sum(r["role"] == "as before" for r in rat["rows"]) == 1
    assert (rat["chosen"]["w_superstar"], rat["chosen"]["w_meh"]) in pairs
    assert rat["chosen_is_prior"] == (rat["chosen"] == rat["prior"])
    assert rat["superstar_threshold"] == 5.0
    assert meta["deck_tune"]["w_superstar"] == [1.0, 3.0]
    assert meta["deck_tune"]["superstar_threshold"] == 5.0
    assert yaml.safe_load(res["yaml"])["deck"]["profile"]["w_superstar"] == float(
        rat["chosen"]["w_superstar"]
    )
    e007_before = (world.docs / E007_DOC).read_text()
    e007 = (docs / E007_DOC).read_text()
    block7 = _block(e007, "TUNING:E007")
    assert "pending" not in block7 and "| chosen |" in block7
    assert "tuned on MovieLens (research licence)" in block7
    assert _strip(e007) == _strip(e007_before)
    assert "deck:" in res["yaml"] and "likes_per_interest" in res["yaml"]
    assert yaml.safe_load(res["yaml"])["deck"]["history"].keys() == set(grids)

    for name, tag in DOCS.items():
        before = (world.docs / name).read_text()
        after = (docs / name).read_text()
        block = _block(after, f"TUNING:{tag}")
        assert "pending" not in block
        assert "derived from MovieLens (research use only)" in block
        assert "tuned on MovieLens (research licence)" in block
        assert "Tune half only" in block
        # the other blocks and everything outside are untouched
        assert _block(after, f"BAR:{tag}") == _block(before, f"BAR:{tag}")
        assert _block(after, f"METRICS:{tag}") == _block(before, f"METRICS:{tag}")
        assert _strip(after) == _strip(before)
    assert "| chosen |" in _block((docs / "E004_history.md").read_text(), "TUNING:E004")


def test_tune_does_not_write_params(world: World) -> None:
    before = world.params.read_bytes()
    out = world.root / "deck_tuning2.json"
    assert _cli(world, "tune", out, _copy_docs(world, "docs_tune2")) == 0
    assert world.params.read_bytes() == before


def test_tune_runs_are_identical(world: World) -> None:
    outs = []
    for i in range(2):
        out = world.root / f"deck_tuning_rep{i}.json"
        assert _cli(world, "tune", out, _copy_docs(world, f"docs_rep{i}")) == 0
        res = json.loads(out.read_text())
        res["meta"].pop("run_seconds")
        outs.append(res)
    assert outs[0] == outs[1]


# ---- report --------------------------------------------------------------------


def test_report_only_evaluates_report_users_and_fills_blocks(
    world: World, ctx: deck_eval.DeckContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _record_runs(monkeypatch)
    docs = _copy_docs(world, "docs_report")
    out = world.root / "deck_metrics.json"
    assert _cli(world, "report", out, docs) == 0
    report_ids = {u.user_id for u in ctx.report}
    assert seen and all(set(ids) == report_ids for ids in seen)

    res = json.loads(out.read_text())
    assert res["meta"]["split"] == "report"
    assert res["meta"]["n_users_evaluated"] == len(ctx.report)
    assert list(res["policies"]) == list(deck_eval.REPORT_POLICIES)
    for block in res["policies"].values():
        assert block["n_users"] == len(ctx.report)
        assert set(block["cohorts"]) == {"mainstream", "middle", "niche"}
        assert "tail_recall_at_k" in block["ranking"]

    e004 = (docs / "E004_history.md").read_text()
    e005 = (docs / "E005_discovery.md").read_text()
    m4, m5 = _block(e004, "METRICS:E004"), _block(e005, "METRICS:E005")
    for policy in ("popularity", "knn-tfidf", "history"):
        assert f"| {policy} |" in m4
    assert "| discovery |" not in m4
    assert "Per-source breakdown" in m4
    for policy in deck_eval.E005_POLICIES:
        assert f"| {policy} |" in m5
    assert "| policy | cohort | n_users |" in m5  # the cohort table follows
    for block in (m4, m5, _block(e004, "BAR:E004"), _block(e005, "BAR:E005")):
        assert "pending" not in block
        assert "Report half only" in block
        assert f"n = {len(ctx.report)} users" in block
        assert "seed 42" in block and "2 session rounds" in block
        assert "derived from MovieLens (research use only)" in block
        assert "weights tuned on MovieLens (research licence)" in block
        assert "today's TMDB popularity" in block

    bar4, bar5 = _block(e004, "BAR:E004"), _block(e005, "BAR:E005")
    assert "| check | value [CI] | target | result | CIs overlap? |" in bar4
    assert "history_yield vs popularity" in bar4 and "coverage" in bar4
    assert bar4.count("| pass |") + bar4.count("| miss |") == 2
    assert "recall@5 vs knn-tfidf" in bar5 and "hit_rate@5 vs knn-tfidf" in bar5
    assert "ranking coverage" in bar5 and "Niche variant" in bar5
    rows = [ln for ln in bar5.splitlines() if ln.startswith("| M5.3")]
    assert len(rows) == 6
    for ln in rows:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        assert cells[3] in ("pass", "miss") and cells[4] in ("yes", "no", "n/a (no CI)")

    for name, tag in DOCS.items():
        before = (world.docs / name).read_text()
        after = (docs / name).read_text()
        assert _block(after, f"TUNING:{tag}") == _block(before, f"TUNING:{tag}")
        assert _strip(after) == _strip(before)


def test_report_second_run_is_identical(world: World) -> None:
    runs = []
    for i in range(2):
        docs = _copy_docs(world, f"docs_report_rep{i}")
        out = world.root / f"deck_metrics_rep{i}.json"
        assert _cli(world, "report", out, docs) == 0
        res = json.loads(out.read_text())
        res["meta"].pop("run_seconds")
        runs.append((res, [(docs / n).read_text() for n in (*DOCS, E006_DOC)]))
    assert runs[0] == runs[1]


def test_report_with_jobs_matches_serial(world: World) -> None:
    docs1, docs2 = _copy_docs(world, "docs_j1"), _copy_docs(world, "docs_j2")
    out1, out2 = world.root / "m_j1.json", world.root / "m_j2.json"
    assert _cli(world, "report", out1, docs1, "--jobs", "1") == 0
    assert _cli(world, "report", out2, docs2, "--jobs", "2") == 0
    a, b = json.loads(out1.read_text()), json.loads(out2.read_text())
    assert a["meta"].pop("jobs") == 1 and b["meta"].pop("jobs") == 2
    a["meta"].pop("run_seconds")
    b["meta"].pop("run_seconds")
    assert a == b
    assert a["verdict"] == b["verdict"]
    for name in (*DOCS, E006_DOC):
        assert (docs1 / name).read_text() == (docs2 / name).read_text()


def test_cli_errors(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    out = world.root / "x.json"
    docs = _copy_docs(world, "docs_err")
    assert _cli(world, "report", out, docs, "--jobs", "0") != 0
    missing = world.root / "nope.parquet"
    rc = deck_eval.main(
        ["tune", "--interactions", str(missing), "--params", str(world.params)]
    )
    assert rc != 0
    assert "not found" in capsys.readouterr().err
    (docs / "E004_history.md").write_text("no markers here", encoding="utf-8")
    assert _cli(world, "report", out, docs) != 0
    assert not out.exists()


# ---- E006: mixer verdict, M5.4 bar, example decks -----------------------------------


def _stat(mean: float, half: float = 0.1) -> dict[str, float]:
    return {"mean": mean, "ci_low": mean - half, "ci_high": mean + half}


def _entry(history: float, watchlist: float, coverage: float, half: float = 0.1) -> Any:
    return {
        "session": {
            "history_yield": _stat(history, half),
            "watchlist_yield": _stat(watchlist, half),
        },
        "coverage_session": coverage,
    }


def _fake(v1: Any, fixed: Any) -> dict[str, Any]:
    """popularity history_yield 10 (0.9 x = 9), knn-tfidf watchlist_yield 1."""
    return {
        "popularity": _entry(10.0, 0.5, 0.02),
        "knn-tfidf": _entry(5.0, 1.0, 0.1),
        "deck-v1": v1,
        "deck-fixed": fixed,
    }


GOOD = _entry(9.5, 2.0, 0.1)  # passes all three M5.4 checks
LOW_COV = _entry(9.5, 2.0, 0.01)  # misses coverage only


def test_verdict_more_checks_wins() -> None:
    v = deck_eval.mix_verdict(_fake(GOOD, LOW_COV), 0.05)
    assert v["adaptive"] is True
    assert v["checks_passed"] == {"deck-v1": 3, "deck-fixed": 2}
    assert "more M5.4 checks" in v["reason"]
    # more checks wins even when the other variant has the higher watchlist yield
    v = deck_eval.mix_verdict(_fake(LOW_COV, _entry(9.5, 9.0, 0.1)), 0.05)
    assert v["adaptive"] is False
    assert v["checks_passed"] == {"deck-v1": 2, "deck-fixed": 3}
    # a failed history check counts too
    v = deck_eval.mix_verdict(_fake(_entry(8.0, 2.0, 0.1), GOOD), 0.05)
    assert v["adaptive"] is False and v["checks_passed"]["deck-v1"] == 2


def test_verdict_equal_checks_higher_watchlist_unless_cis_overlap() -> None:
    fixed_higher = _entry(9.5, 3.0, 0.1)
    v = deck_eval.mix_verdict(_fake(GOOD, fixed_higher), 0.05)
    assert v["adaptive"] is False and v["cis_overlap"] is False
    assert v["checks_passed"] == {"deck-v1": 3, "deck-fixed": 3}
    higher_v1 = _entry(9.5, 4.0, 0.1)
    v = deck_eval.mix_verdict(_fake(higher_v1, GOOD), 0.05)
    assert v["adaptive"] is True and "overlap" not in v["reason"]
    # CIs overlap: keep adaptive whichever mean is higher
    for fixed in (_entry(9.5, 2.05, 0.1), _entry(9.5, 1.95, 0.1)):
        v = deck_eval.mix_verdict(_fake(GOOD, fixed), 0.05)
        assert v["adaptive"] is True and v["cis_overlap"] is True
        assert "CIs overlap; kept adaptive" in v["reason"]
    # a missing watchlist mean keeps adaptive
    nan = _entry(9.5, float("nan"), 0.1)
    assert deck_eval.mix_verdict(_fake(GOOD, nan), 0.05)["adaptive"] is True


def test_bar_table_e006_has_three_checks_per_deck() -> None:
    table = deck_eval.bar_table_e006(_fake(GOOD, LOW_COV), 0.05, "NOTE")
    rows = [ln for ln in table.splitlines() if ln.startswith("| M5.4")]
    assert len(rows) == 6
    assert sum("deck-v1" in r for r in rows) == 3
    assert [r.count("| pass |") for r in rows] == [1, 1, 1, 1, 1, 0]
    assert "0.9 x popularity" in rows[0]
    assert table.endswith("NOTE")


def _toy_items(n: int = 120) -> tuple[ItemIndex, np.ndarray]:
    """n films: ids 1..n, popularity a seeded permutation, six cycled genres,
    languages alternating en / fr, every film released before the cutoff."""
    rng = np.random.default_rng(3)
    genre_ids = np.array([18, 27, 35, 36, 878, 10749], dtype=np.int64)
    genres = np.zeros((n, len(genre_ids)), dtype=bool)
    genres[np.arange(n), np.arange(n) % len(genre_ids)] = True
    items = ItemIndex(
        movie_ids=np.arange(1, n + 1, dtype=np.int64),
        popularity=rng.permutation(n).astype(np.float64) + 1.0,
        release_ts=np.zeros(n, dtype=np.int64),
        genres=genres,
        genre_ids=genre_ids,
    )
    return items, np.where(np.arange(n) % 4 < 2, "en", "fr")


def _col(items: ItemIndex, genre: int) -> np.ndarray:
    return np.asarray(items.genres[:, list(items.genre_ids).index(genre)])


def test_example_users_follow_the_brief_and_are_deterministic() -> None:
    items, lang = _toy_items()
    a, b, c = deck_eval.example_users(items, lang)
    assert deck_eval.example_users(items, lang) == [a, b, c]
    ids = items.movie_ids
    row = {int(m): i for i, m in enumerate(ids)}

    # (a) the 20 most popular Science Fiction films, most popular first
    scifi = np.flatnonzero(_col(items, 878))
    want = scifi[np.argsort(-items.popularity[scifi], kind="stable")][:20]
    assert [m for m, _ in a.feedback] == [int(ids[r]) for r in want]
    assert {act for _, act in a.feedback} == {Action.LIKE}

    # (b) 20 popular Romance / Comedy likes, 5 Horror dislikes, no film twice
    likes = [row[m] for m, act in b.feedback if act is Action.LIKE]
    dislikes = [row[m] for m, act in b.feedback if act is Action.DISLIKE]
    assert len(likes) == 20 and len(dislikes) == 5 and not set(likes) & set(dislikes)
    assert all(_col(items, 10749)[r] or _col(items, 35)[r] for r in likes)
    assert all(_col(items, 27)[r] for r in dislikes)
    horror = np.flatnonzero(_col(items, 27))
    top_horror = horror[np.argsort(-items.popularity[horror])][:5]
    assert dislikes == top_horror.tolist()

    # (c) Drama / History inside the 0.3 to 0.7 percentile band, French first
    rows_c = [row[m] for m, _ in c.feedback]
    pct = items.popularity_pct
    assert len(rows_c) >= 3
    assert all(0.3 <= pct[r] <= 0.7 for r in rows_c)
    assert all(_col(items, 18)[r] or _col(items, 36)[r] for r in rows_c)
    flags = [bool(lang[r] != "en") for r in rows_c]
    assert flags == sorted(flags, reverse=True)  # non-English films lead
    assert flags[0]
    # without a language column the order is popularity alone
    _, _, c2 = deck_eval.example_users(items, None)
    pops = [items.popularity[row[m]] for m, _ in c2.feedback]
    assert pops == sorted(pops, reverse=True)


def test_example_users_skip_films_without_a_release_date() -> None:
    items, lang = _toy_items()
    scifi = np.flatnonzero(_col(items, 878))
    top = int(scifi[np.argmax(items.popularity[scifi])])
    undated = items.release_ts.copy()
    undated[top] = np.iinfo(np.int64).max
    a, _, _ = deck_eval.example_users(replace(items, release_ts=undated), lang)
    assert int(items.movie_ids[top]) not in {m for m, _ in a.feedback}
    assert len(a.feedback) == 19  # the toy catalog has 20 sci-fi films


def test_example_decks_on_the_synthetic_catalog(ctx: deck_eval.DeckContext) -> None:
    text = deck_eval.example_decks(ctx)
    assert text == deck_eval.example_decks(ctx)
    assert "Film data comes from TMDB" in text
    assert text.count("| position | title | year | source |") == 3
    titles = set(pd.read_csv(FIX / "movies.csv")["title"].fillna(""))
    sources = {"history", "discovery", "explore"}
    rows = [ln for ln in text.splitlines() if re.match(r"\| \d+ \|", ln)]
    assert rows
    for ln in rows:
        _, _, title, year, source, _ = (c.strip() for c in ln.split("|"))
        assert title in titles and source in sources
        assert re.fullmatch(r"\d{4}", year)


def test_report_fills_the_e006_blocks(world: World, ctx: deck_eval.DeckContext) -> None:
    docs = _copy_docs(world, "docs_e006")
    out = world.root / "deck_metrics_e006.json"
    assert _cli(world, "report", out, docs) == 0
    res = json.loads(out.read_text())
    assert {"explore", "deck-fixed", "deck-v1"} <= set(res["policies"])
    for name in ("explore", "deck-fixed", "deck-v1"):
        assert res["policies"][name]["n_users"] == len(ctx.report)

    before = (world.docs / E006_DOC).read_text()
    after = (docs / E006_DOC).read_text()
    assert _strip(after) == _strip(before)  # nothing outside the blocks changes
    for marker in E006_BLOCKS:
        assert "pending" not in _block(after, marker)
    metrics = _block(after, "METRICS:E006")
    for name in deck_eval.E006_POLICIES:
        assert f"| {name} |" in metrics
    assert "| deck-v1 | history |" in metrics and "| deck-fixed | history |" in metrics
    assert "| policy | cohort | n_users |" in metrics
    assert "| deck-v1 | niche |" in metrics and "| explore | niche |" not in metrics
    bar = _block(after, "BAR:E006")
    assert len([ln for ln in bar.splitlines() if ln.startswith("| M5.4")]) == 6
    assert "0.9 x popularity" in bar
    verdict = _block(after, "VERDICT:E006")
    for block in (metrics, bar, verdict):
        assert "derived from MovieLens (research use only)" in block
    v = res["verdict"]
    assert isinstance(v["adaptive"], bool)
    assert f"`deck.mix.adaptive: {str(v['adaptive']).lower()}`" in verdict
    assert v["reason"] in verdict
    assert v["checks_passed"].keys() == {"deck-v1", "deck-fixed"}
    assert "Film data comes from TMDB" in _block(after, "EXAMPLES:E006")
    for name, tag in DOCS.items():  # the E004 / E005 blocks keep working
        assert "pending" not in _block((docs / name).read_text(), f"BAR:{tag}")
