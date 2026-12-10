"""End-to-end test of the M2.R path on a synthetic MovieLens-format zip.

The real run only swaps the input zip, so this test builds a tiny catalog from
the M3.1 fixture, a MovieLens-shaped zip that maps onto it, feature files and
copies of the experiment records, then runs `movielens.main` followed by
`evaluate.main` with every path pointing into tmp.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml  # type: ignore[import-untyped]

from apps.eval import evaluate, movielens
from apps.eval.seed_lists import replace_block
from apps.eval.simulator import SimUser
from apps.features.build import build, write_outputs
from apps.features.io import load_item_vectors, normalized_rows
from apps.recsys.baselines import PopularityPolicy
from apps.recsys.diversified import load_clusters
from apps.recsys.items import ItemIndex
from apps.recsys.policy import Card, Policy, UserState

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
DOCS = ("E000_baselines.md", "E001_knn.md", "E002_clustering.md", "E003_text.md")
MARKERS = {
    "E000_baselines.md": "METRICS:E000",
    "E001_knn.md": "METRICS:E001",
    "E002_clustering.md": "METRICS:E002",
    "E003_text.md": "METRICS:E003",
}
ALL_POLICIES = [
    "random",
    "popularity",
    "genre",
    "knn-tfidf",
    "knn-embeddings",
    "knn-diverse",
]

DAY = 86_400
TS_2006 = 1_136_073_600  # 2006-01-01 UTC: film 12 (released 2010) is not out yet
TS_2012 = 1_325_376_000  # 2012-01-01 UTC: every dated film is out
TS_2004 = 1_072_915_200  # 2004-01-01 UTC

N_NORMAL_USERS = 20
NO_RELEVANT_USER = 100
TOO_FEW_USER = 101
MIN_RATINGS = 8
N_USERS_SAMPLE = 15


def _tables() -> dict[str, pd.DataFrame]:
    return {t: pd.read_csv(FIX / f"{t}.csv") for t in TABLES}


def _ratings_rows() -> list[tuple[int, int, float, int]]:
    """(userId, movieId, rating, timestamp); MovieLens movieId = 10 * TMDB id."""
    rng = np.random.default_rng(0)
    scale = [1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
    dated = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]  # film 11 has no date, 12 is 2010
    rows: list[tuple[int, int, float, int]] = []
    for uid in range(1, N_NORMAL_USERS + 1):
        # Half the users rate in 2006 (film 12 not yet out), half in 2012.
        base = TS_2006 if uid % 2 else TS_2012
        pool = dated if uid % 2 else [*dated, 12]
        films = rng.permutation(pool)[:9].tolist()
        for i, film in enumerate(films):
            rows.append(
                (uid, film * 10, float(rng.choice(scale)), base + uid * DAY + i * DAY)
            )
    # No relevant film: the last two ratings are films that are not out at the
    # cutoff (12 is released in 2010, 11 has no date), so nothing is eligible.
    for i, film in enumerate([1, 2, 3, 4, 5, 6, 7, 8, 12, 11]):
        rows.append((NO_RELEVANT_USER, film * 10, 4.0, TS_2004 + i * DAY))
    # Too few ratings.
    for i, film in enumerate([1, 2, 3, 4, 5]):
        rows.append((TOO_FEW_USER, film * 10, 5.0, TS_2012 + i * DAY))
    return rows


def _write_zip(path: Path) -> None:
    rows = _ratings_rows()
    ratings = "userId,movieId,rating,timestamp\n" + "".join(
        f"{u},{m},{r},{t}\n" for u, m, r, t in rows
    )
    films = range(1, 13)
    links = "movieId,imdbId,tmdbId\n" + "".join(
        f"{f * 10},{f:07d},{f}\n" for f in films
    )
    movies = "movieId,title,genres\n" + "".join(
        f"{f * 10},Film {f} (2000),Drama\n" for f in films
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("ml-latest-small/ratings.csv", ratings)
        zf.writestr("ml-latest-small/links.csv", links)
        zf.writestr("ml-latest-small/movies.csv", movies)


@dataclass(frozen=True)
class World:
    root: Path
    curated: Path
    features: Path
    docs: Path
    params: Path
    zip_path: Path


def _make_world(root: Path) -> World:
    tables = _tables()
    curated, features = root / "curated", root / "features"
    curated.mkdir()
    features.mkdir()
    for name, df in tables.items():
        df.to_parquet(curated / f"{name}.parquet", index=False)
    ids = np.sort(tables["movies"]["movie_id"].to_numpy(dtype=np.int64))
    pd.DataFrame({"movie_id": ids, "catalog_version": "vtest"}).to_parquet(
        curated / "catalog.parquet", index=False
    )

    fparams = json.loads((FIX / "params.json").read_text())
    payload, manifest = build(ids, tables, fparams, "vtest")
    write_outputs(features, payload, manifest)
    rng = np.random.default_rng(1)
    E = rng.normal(size=(len(ids), 8)).astype(np.float32)
    np.savez_compressed(
        features / "text_embeddings.npz",
        movie_ids=ids,
        E=E,
        missing_text=np.zeros(len(ids), dtype=bool),
    )
    pd.DataFrame({"movie_id": ids, "cluster": ids % 3}).to_parquet(
        features / "clusters.parquet", index=False
    )

    docs = root / "docs"
    docs.mkdir()
    for name in DOCS:
        # The repo's records hold real results by now; start from the placeholder.
        text = (REPO / "docs" / "experiments" / name).read_text()
        (docs / name).write_text(
            replace_block(text, MARKERS[name], "pending M2.R"), encoding="utf-8"
        )

    cfg = yaml.safe_load((REPO / "params.yaml").read_text())
    cfg["features"]["weights"] = fparams["weights"]
    cfg["eval"].update(
        n_users=N_USERS_SAMPLE,
        n_boot=50,
        n_rounds=2,
        batch_size=3,
        k=5,
        min_ratings=MIN_RATINGS,
    )
    params = root / "params.yaml"
    params.write_text(yaml.safe_dump(cfg))

    zip_path = root / "ml-latest-small.zip"
    _write_zip(zip_path)
    return World(root, curated, features, docs, params, zip_path)


def _run_movielens(w: World) -> Path:
    out = w.root / "eval" / "interactions.parquet"
    rc = movielens.main(
        [
            "--zip", str(w.zip_path),
            "--catalog", str(w.curated / "catalog.parquet"),
            "--variant", "ml-latest-small",
            "--min-ratings", str(MIN_RATINGS),
            "--out", str(out),
            "--stats", str(w.root / "eval" / "coverage.json"),
            "--report", str(w.root / "eval" / "coverage.md"),
        ]
    )  # fmt: skip
    assert rc == 0
    return out


def _run_evaluate(
    w: World, interactions: Path, out: Path, docs: Path
) -> dict[str, Any]:
    rc = evaluate.main(
        [
            "--params", str(w.params),
            "--interactions", str(interactions),
            "--curated-dir", str(w.curated),
            "--features-dir", str(w.features),
            "--out", str(out),
            "--docs-dir", str(docs),
        ]
    )  # fmt: skip
    assert rc == 0
    result: dict[str, Any] = json.loads(out.read_text())
    return result


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> World:
    return _make_world(tmp_path_factory.mktemp("m2r"))


@pytest.fixture(scope="module")
def interactions(world: World) -> Path:
    return _run_movielens(world)


@pytest.fixture(scope="module")
def run1(world: World, interactions: Path) -> dict[str, Any]:
    docs = world.root / "docs_run1"
    shutil.copytree(world.docs, docs)
    return _run_evaluate(world, interactions, world.root / "metrics1.json", docs)


def _block(text: str, marker: str) -> str:
    m = re.search(
        rf"<!-- {re.escape(marker)} -->(.*?)<!-- /{re.escape(marker)} -->",
        text,
        re.DOTALL,
    )
    assert m is not None
    return m.group(1)


def _strip(text: str, marker: str) -> str:
    return re.sub(
        rf"<!-- {re.escape(marker)} -->.*?<!-- /{re.escape(marker)} -->",
        "",
        text,
        flags=re.DOTALL,
    )


# ---- end to end ----------------------------------------------------------------


def test_metrics_json_has_every_policy(run1: dict[str, Any]) -> None:
    assert list(run1["policies"]) == ALL_POLICIES
    for name, block in run1["policies"].items():
        assert set(block) >= {
            "session",
            "ranking",
            "coverage_session",
            "coverage_ranking",
        }, name
        for key in (
            "history_yield",
            "label_yield",
            "watchlist_yield",
            "ild",
            "pop_pct",
        ):
            assert key in block["session"], (name, key)
        for key in ("recall_at_k", "ndcg_at_k", "hit_rate_at_k", "ild", "pop_pct"):
            assert key in block["ranking"], (name, key)
        assert 0.0 <= block["coverage_session"] <= 1.0
        assert 0.0 <= block["coverage_ranking"] <= 1.0


def test_metric_ranges(run1: dict[str, Any]) -> None:
    for name, block in run1["policies"].items():
        for key in ("history_yield", "label_yield", "watchlist_yield"):
            for stat in ("mean", "ci_low", "ci_high"):
                assert 0.0 <= block["session"][key][stat] <= 100.0, (name, key, stat)
        for key in ("recall_at_k", "ndcg_at_k"):
            for stat in ("mean", "ci_low", "ci_high"):
                assert 0.0 <= block["ranking"][key][stat] <= 1.0, (name, key, stat)
        assert 0.0 <= block["session"]["pop_pct"]["mean"] <= 1.0


def test_meta_and_drop_counts(run1: dict[str, Any]) -> None:
    meta = run1["meta"]
    assert meta["licence"] == "derived from MovieLens (research use only)"
    assert meta["variant"] == "ml-latest-small"
    assert meta["catalog_version"] == "vtest"
    assert meta["params_hash"]
    assert meta["n_users_sampled"] == N_USERS_SAMPLE
    assert meta["n_users_available"] == N_NORMAL_USERS
    assert meta["drops"]["users_total"] == N_NORMAL_USERS + 2
    assert meta["drops"]["fewer_than_min_ratings"] == 1
    assert meta["drops"]["no_relevant_films"] == 1
    assert meta["drops"]["no_history"] == 0
    assert meta["eval"]["k"] == 5
    assert meta["eval"]["policies"] == ALL_POLICIES


def test_every_policy_saw_the_same_users(run1: dict[str, Any]) -> None:
    counts = {name: b["n_users"] for name, b in run1["policies"].items()}
    assert set(counts.values()) == {N_USERS_SAMPLE}
    for name, block in run1["policies"].items():
        assert block["session"]["history_yield"]["n_users"] == N_USERS_SAMPLE, name


def test_docs_blocks_replaced_and_rest_untouched(
    world: World, run1: dict[str, Any]
) -> None:
    docs = world.root / "docs_run1"
    sample = run1["meta"]["n_users_sampled"]
    for name in DOCS:
        marker = MARKERS[name]
        before = (world.docs / name).read_text()
        after = (docs / name).read_text()
        assert "pending M2.R" in _block(before, marker)
        block = _block(after, marker)
        assert "pending M2.R" not in block, name
        assert f"n = {sample} users, ml-latest-small, seed 42" in block
        assert "derived from MovieLens (research use only)" in block
        assert "pop_pct" in block
        assert "recall@5" in block and "ndcg@5" in block
        assert _strip(before, marker) == _strip(after, marker), name
    e000 = _block((docs / "E000_baselines.md").read_text(), "METRICS:E000")
    for policy in ALL_POLICIES:
        assert f"| {policy} |" in e000
    e002 = _block((docs / "E002_clustering.md").read_text(), "METRICS:E002")
    assert "| knn-diverse |" in e002 and "| knn-tfidf |" in e002
    # The SEEDLISTS block of E002 belongs to another stage and stays as it was.
    assert _block(
        (docs / "E002_clustering.md").read_text(), "SEEDLISTS:E002"
    ) == _block((world.docs / "E002_clustering.md").read_text(), "SEEDLISTS:E002")


def test_cell_format(world: World, run1: dict[str, Any]) -> None:
    block = _block(
        (world.root / "docs_run1" / "E001_knn.md").read_text(), "METRICS:E001"
    )
    row = next(line for line in block.splitlines() if line.startswith("| random |"))
    cells = [c.strip() for c in row.strip("|").split("|")]
    assert len(cells) == 9
    assert re.fullmatch(r"\d+\.\d \[\d+\.\d, \d+\.\d\]", cells[1])  # yield, 1 decimal
    assert re.fullmatch(r"\d\.\d{3} \[\d\.\d{3}, \d\.\d{3}\]", cells[4])  # recall
    assert re.fullmatch(r"\d\.\d{3}", cells[8])  # coverage, no CI


def test_second_run_is_identical(
    world: World, interactions: Path, run1: dict[str, Any]
) -> None:
    docs = world.root / "docs_run2"
    shutil.copytree(world.docs, docs)
    run2 = _run_evaluate(world, interactions, world.root / "metrics2.json", docs)
    run1 = json.loads(json.dumps(run1))
    for run in (run1, run2):
        run["meta"].pop("run_seconds")
    assert run1 == run2
    for name in DOCS:
        assert (docs / name).read_text() == (
            world.root / "docs_run1" / name
        ).read_text()


def test_missing_zip_is_a_clear_error(
    world: World, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = movielens.main(
        ["--zip", str(world.root / "nope.zip"), "--out", str(world.root / "x.parquet")]
    )
    assert rc != 0
    assert "MovieLens zip not found" in capsys.readouterr().err


# ---- leakage -------------------------------------------------------------------


class Recorder:
    """Wraps a policy and logs what it returns for which user."""

    def __init__(self, inner: Policy) -> None:
        self.inner = inner
        self.name = inner.name
        self.calls: list[tuple[int, list[int]]] = []

    def next_cards(self, state: UserState, n: int) -> list[Card]:
        cards = self.inner.next_cards(state, n)
        self.calls.append((state.user_id, [c.movie_id for c in cards]))
        return cards


def test_no_film_released_after_the_cutoff_is_ever_shown(
    world: World, interactions: Path
) -> None:
    cur, feat = world.curated, world.features
    items = ItemIndex.from_paths(
        cur / "catalog.parquet", cur / "movies.parquet", cur / "movie_genres.parquet"
    )
    cfg = yaml.safe_load(world.params.read_text())
    vectors = load_item_vectors(
        feat / "item_vectors.npz", feat / "manifest.json", cfg["features"]["weights"]
    )
    emb = evaluate.load_embeddings(feat / "text_embeddings.npz", items)
    clusters = load_clusters(feat / "clusters.parquet", items)
    params = evaluate.EvalParams.from_cfg(cfg["eval"])
    built = evaluate.build_policies(
        params.policies, items, vectors, emb, clusters, cfg["recsys"]
    )
    policies = {n: Recorder(p) for n, p in built.items()}

    users, _ = evaluate.prepare_users(pd.read_parquet(interactions), items, params)
    # Users who rate in 2006 cannot be shown film 12 (released 2010-10-29).
    early = [u for u in users if u.cutoff_ts < 1_288_000_000]
    assert early, "fixture must contain users whose cutoff precedes film 12"
    evaluate.evaluate_users(
        policies,
        users,
        items,
        normalized_rows(vectors.X),
        params,  # type: ignore[arg-type]
    )

    cutoff: dict[int, int] = {u.user_id: u.cutoff_ts for u in users}
    release = dict(
        zip(items.movie_ids.tolist(), items.release_ts.tolist(), strict=True)
    )
    seen_users: dict[str, set[int]] = {}
    for name, rec in policies.items():
        assert rec.calls, name
        for uid, shown in rec.calls:
            for movie in shown:
                assert release[movie] <= cutoff[uid], (name, uid, movie)
        seen_users[name] = {uid for uid, _ in rec.calls}
    assert all(s == {u.user_id for u in users} for s in seen_users.values())
    # Film 12 is never shown to a user whose cutoff precedes its release.
    early_ids = {u.user_id for u in early}
    for rec in policies.values():
        assert not any(uid in early_ids and 12 in shown for uid, shown in rec.calls)


def test_sample_is_seeded_and_sorted(world: World, interactions: Path) -> None:
    cur = world.curated
    items = ItemIndex.from_paths(
        cur / "catalog.parquet", cur / "movies.parquet", cur / "movie_genres.parquet"
    )
    params = evaluate.EvalParams()
    users, _ = evaluate.prepare_users(pd.read_parquet(interactions), items, params)
    a = evaluate.sample_users(users, 7, seed=3)
    b = evaluate.sample_users(list(reversed(users)), 7, seed=3)
    assert [u.user_id for u in a] == [u.user_id for u in b]
    assert [u.user_id for u in a] == sorted(u.user_id for u in a)
    assert len(evaluate.sample_users(users, 10_000, seed=3)) == len(users)


def test_eligible_set_comes_from_the_users_cutoff() -> None:
    items = ItemIndex(
        movie_ids=np.array([1, 2, 3], dtype=np.int64),
        popularity=np.array([3.0, 2.0, 1.0]),
        release_ts=np.array([10, 20, 30], dtype=np.int64),
        genres=np.zeros((3, 1), dtype=bool),
        genre_ids=np.array([1], dtype=np.int64),
    )
    user = SimUser(user_id=1, cutoff_ts=20, pre={1: 5.0}, post=frozenset({3}))
    assert not evaluate._has_relevant(user, items)  # film 3 is out only at ts 30
    late = SimUser(user_id=1, cutoff_ts=30, pre={1: 5.0}, post=frozenset({3}))
    assert evaluate._has_relevant(late, items)


# ---- Phase 5 harness: split, modes, cohorts, CLI ---------------------------------


def _users(n: int, first: int = 1) -> list[SimUser]:
    return [
        SimUser(first + i, 100, {1: 5.0, 2: 1.0}, frozenset({3 + i % 5}))
        for i in range(n)
    ]


def _toy_items() -> ItemIndex:
    n = 10
    return ItemIndex(
        movie_ids=np.arange(1, n + 1, dtype=np.int64),
        popularity=np.arange(1, n + 1, dtype=np.float64),
        release_ts=np.zeros(n, dtype=np.int64),
        genres=np.zeros((n, 1), dtype=bool),
        genre_ids=np.array([1], dtype=np.int64),
    )


def test_eval_params_validate_new_fields() -> None:
    p = evaluate.EvalParams.from_cfg({"tail_pct": 0.4, "split_frac": 0.3})
    assert (p.tail_pct, p.split_frac, p.deck_rounds) == (0.4, 0.3, 10)
    for bad in (
        {"tail_pct": 0.0},
        {"tail_pct": 1.0},
        {"split_frac": 0.0},
        {"split_frac": 1.0},
        {"deck_rounds": 0},
    ):
        with pytest.raises(ValueError):
            evaluate.EvalParams.from_cfg(bad)


def test_split_users_disjoint_covering_deterministic_and_order_free() -> None:
    users = _users(21, first=5)
    tune, report = evaluate.split_users(users, 0.4, seed=3)
    assert len(tune) == round(0.4 * 21)
    ids = [u.user_id for u in tune] + [u.user_id for u in report]
    assert sorted(ids) == sorted(u.user_id for u in users)
    assert len(set(ids)) == len(ids)
    assert [u.user_id for u in tune] == sorted(u.user_id for u in tune)
    assert [u.user_id for u in report] == sorted(u.user_id for u in report)
    assert evaluate.split_users(users, 0.4, seed=3) == (tune, report)
    assert evaluate.split_users(list(reversed(users)), 0.4, seed=3) == (tune, report)
    other, _ = evaluate.split_users(users, 0.4, seed=4)
    assert [u.user_id for u in other] != [u.user_id for u in tune]
    assert evaluate.split_users([], 0.5, seed=0) == ([], [])


def test_modes_skip_a_mode_and_coverage_is_nan() -> None:
    items = _toy_items()
    policies = {"popularity": PopularityPolicy(items)}
    users = _users(4)
    params = evaluate.EvalParams(n_boot=20, n_rounds=2, batch_size=2, k=3)
    res = evaluate.evaluate_users(
        policies, users, items, None, params, modes=("ranking",)
    )["popularity"]
    assert res.session == [] and res.session_lists == []
    assert len(res.ranking) == 4 and len(res.ranking_lists) == 4
    assert "tail_recall_at_k" in res.ranking[0]
    summary = evaluate.summarize({"popularity": res}, 10, params)["popularity"]
    assert math.isnan(summary["coverage_session"])
    assert not math.isnan(summary["coverage_ranking"])
    assert summary["session"] == {}
    assert summary["n_users"] == 4
    with pytest.raises(ValueError):
        evaluate.evaluate_users(policies, users, items, None, params, modes=("x",))


def test_session_mode_carries_tail_and_source_metrics() -> None:
    items = _toy_items()
    policies = {"popularity": PopularityPolicy(items)}
    params = evaluate.EvalParams(n_boot=20, n_rounds=2, batch_size=2, k=3)
    res = evaluate.evaluate_users(
        policies, _users(3), items, None, params, modes=("session",)
    )["popularity"]
    assert res.ranking == [] and res.ranking_lists == []
    row = res.session[0]
    assert "tail_watchlist_yield" in row
    shares = [v for k, v in row.items() if k.startswith("share:")]
    assert shares and sum(shares) == pytest.approx(1.0)
    summary = evaluate.summarize({"popularity": res}, 10, params)["popularity"]
    assert math.isnan(summary["coverage_ranking"])


def test_summarize_cohorts_cover_all_users() -> None:
    items = _toy_items()
    policies = {"popularity": PopularityPolicy(items)}
    users = _users(6)
    params = evaluate.EvalParams(n_boot=20, n_rounds=2, batch_size=2, k=3)
    results = evaluate.evaluate_users(policies, users, items, None, params)
    labels = ["mainstream", "middle", "niche", "niche", "middle", "niche"]
    summary = evaluate.summarize(results, 10, params, labels)["popularity"]
    cohorts = summary["cohorts"]
    assert list(cohorts) == ["mainstream", "middle", "niche"]
    assert [cohorts[c]["n_users"] for c in cohorts] == [1, 2, 3]
    assert sum(c["n_users"] for c in cohorts.values()) == summary["n_users"]
    assert cohorts["niche"]["session"]["history_yield"]["n_users"] == 3
    assert "cohorts" not in evaluate.summarize(results, 10, params)["popularity"]
    with pytest.raises(ValueError):
        evaluate.summarize(results, 10, params, labels[:-1])


def _cli(w: World, interactions: Path, out: Path, docs: Path, *extra: str) -> int:
    return evaluate.main(
        [
            "--params", str(w.params),
            "--interactions", str(interactions),
            "--curated-dir", str(w.curated),
            "--features-dir", str(w.features),
            "--out", str(out),
            "--docs-dir", str(docs),
            *extra,
        ]
    )  # fmt: skip


def test_default_run_has_cohorts_split_and_new_metrics(run1: dict[str, Any]) -> None:
    meta = run1["meta"]
    assert meta["split"] == "all"
    assert meta["rounds"] == 2
    assert meta["modes"] == ["session", "ranking"]
    assert meta["n_users_evaluated"] == N_USERS_SAMPLE
    assert set(meta["cohort_thresholds"]) == {"low", "high"}
    for name, block in run1["policies"].items():
        cohorts = block["cohorts"]
        assert set(cohorts) == {"mainstream", "middle", "niche"}, name
        assert sum(c["n_users"] for c in cohorts.values()) == N_USERS_SAMPLE
        assert "tail_watchlist_yield" in block["session"], name
        assert "tail_recall_at_k" in block["ranking"], name
        assert any(k.startswith("share:") for k in block["session"]), name


def test_split_tune_with_rounds_and_no_docs_leaves_docs_alone(
    world: World, interactions: Path, run1: dict[str, Any]
) -> None:
    docs = world.root / "docs_split"
    shutil.copytree(world.docs, docs)
    out = world.root / "metrics_tune.json"
    args = ("--split", "tune", "--rounds", "2", "--no-docs")
    assert _cli(world, interactions, out, docs, *args) == 0
    for name in DOCS:
        assert (docs / name).read_bytes() == (world.docs / name).read_bytes()
    tune = json.loads(out.read_text())
    n_tune = round(0.5 * N_USERS_SAMPLE)
    assert tune["meta"]["split"] == "tune"
    assert tune["meta"]["rounds"] == 2
    assert tune["meta"]["n_users_evaluated"] == n_tune
    assert tune["meta"]["n_users_sampled"] == N_USERS_SAMPLE
    # cohort labels come from the whole sample, not from the split
    assert tune["meta"]["cohort_thresholds"] == run1["meta"]["cohort_thresholds"]
    for block in tune["policies"].values():
        assert block["n_users"] == n_tune
        assert sum(c["n_users"] for c in block["cohorts"].values()) == n_tune
    report_out = world.root / "metrics_report.json"
    report_args = ("--split", "report", "--no-docs")
    assert _cli(world, interactions, report_out, docs, *report_args) == 0
    report = json.loads(report_out.read_text())
    assert report["policies"]["random"]["n_users"] == N_USERS_SAMPLE - n_tune


def test_overrides_skip_docs_and_restrict_the_run(
    world: World, interactions: Path
) -> None:
    docs = world.root / "docs_override"
    shutil.copytree(world.docs, docs)
    out = world.root / "metrics_override.json"
    args = ("--rounds", "1", "--policies", "popularity,random", "--modes", "session")
    assert _cli(world, interactions, out, docs, *args) == 0
    for name in DOCS:
        assert (docs / name).read_bytes() == (world.docs / name).read_bytes()
    result = json.loads(out.read_text())
    assert list(result["policies"]) == ["popularity", "random"]
    assert result["meta"]["rounds"] == 1
    assert result["meta"]["modes"] == ["session"]
    block = result["policies"]["random"]
    assert block["ranking"] == {}
    assert block["coverage_ranking"] is None
    assert block["session"]["history_yield"]["n_users"] == N_USERS_SAMPLE
    assert _cli(world, interactions, out, docs, "--policies", "nope") != 0
    assert _cli(world, interactions, out, docs, "--modes", "other") != 0
    assert _cli(world, interactions, out, docs, "--rounds", "0") != 0


def test_default_run_still_writes_docs(world: World, run1: dict[str, Any]) -> None:
    for name in DOCS:
        before = (world.docs / name).read_text()
        after = (world.root / "docs_run1" / name).read_text()
        assert before != after


def test_format_deck_table(run1: dict[str, Any]) -> None:
    names = ["random", "popularity"]
    table = evaluate.format_deck_table(run1["policies"], names, 5).splitlines()
    assert table[0] == (
        "| policy | history_yield | watchlist_yield | tail_watchlist_yield "
        "| recall@5 | hit_rate@5 | tail_recall@5 | pop_pct (session) "
        "| coverage (session) | coverage (ranking) |"
    )
    assert len(table) == 2 + len(names)
    assert table[1].count("---") == 10
    for line, name in zip(table[2:], names, strict=True):
        cells = [c.strip() for c in line.strip("|").split("|")]
        assert cells[0] == name and len(cells) == 10
        assert re.fullmatch(r"\d+\.\d \[\d+\.\d, \d+\.\d\]", cells[1])
        assert re.fullmatch(r"\d\.\d{3}|n/a", cells[8])
    # a policy run without a mode shows n/a instead of failing
    summary = {"x": {"session": {}, "ranking": {}, "coverage_session": float("nan")}}
    row = evaluate.format_deck_table(summary, ["x"], 5).splitlines()[2]
    assert row == "| x | " + " | ".join(["n/a"] * 9) + " |"


def test_format_cohort_table(run1: dict[str, Any]) -> None:
    names = ["random", "knn-tfidf"]
    table = evaluate.format_cohort_table(run1["policies"], names, 5).splitlines()
    assert table[0] == (
        "| policy | cohort | n_users | watchlist_yield | tail_watchlist_yield "
        "| recall@5 | tail_recall@5 | pop_pct (ranking) |"
    )
    assert len(table) == 2 + 3 * len(names)
    rows = [[c.strip() for c in line.strip("|").split("|")] for line in table[2:]]
    assert [r[:2] for r in rows] == [
        [n, c] for n in names for c in ("mainstream", "middle", "niche")
    ]
    assert all(len(r) == 8 for r in rows)
    for name in names:
        assert sum(int(r[2]) for r in rows if r[0] == name) == N_USERS_SAMPLE
