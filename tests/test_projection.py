"""Tests for the team projection (G)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from simnba import projection

LEVEL, HOME = 110.0, 3.0


def _stint_frame(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _planted_stints() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two teams (ids 1, 2), six players each, noiseless points from planted effects.

    Both offences of a stint have the same possessions and each team is home equally often.
    """
    rng = np.random.default_rng(7)
    ids = {1: list(range(11, 17)), 2: list(range(21, 27))}
    eff = pd.DataFrame(
        {
            "player_id": ids[1] + ids[2],
            "o_rapm": rng.normal(0, 2, 12),
            "d_rapm": rng.normal(0, 2, 12),
        }
    ).set_index("player_id")
    rows = []
    for g in range(1, 5):
        h, a = (1, 2) if g % 2 else (2, 1)
        for s in range(3):
            hp = list(rng.choice(ids[h], 5, replace=False))
            ap = list(rng.choice(ids[a], 5, replace=False))
            poss = (7, 11, 16)[s]  # same in every game, so home and away possessions balance
            h_rate = LEVEL + HOME + eff.loc[hp, "o_rapm"].sum() - eff.loc[ap, "d_rapm"].sum()
            a_rate = LEVEL + eff.loc[ap, "o_rapm"].sum() - eff.loc[hp, "d_rapm"].sum()
            row: dict[str, object] = {
                "game_id": g,
                "stint": s,
                "home_team_id": h,
                "away_team_id": a,
                "home_pts": poss * h_rate / 100,
                "away_pts": poss * a_rate / 100,
                "home_poss": poss,
                "away_poss": poss,
                "season": "2020-21",
            }
            row.update({f"home_p{i + 1}": p for i, p in enumerate(hp)})
            row.update({f"away_p{i + 1}": p for i, p in enumerate(ap)})
            rows.append(row)
    return _stint_frame(rows), eff.reset_index()


def _project(
    stints: pd.DataFrame,
    table: pd.DataFrame,
    noise: float = 0.0,
    spread: float = 0.0,
    seed: int = 42,
) -> pd.DataFrame:
    shares = projection.oncourt_shares(stints)
    players = list(table["player_id"])
    base_o = table["o_rapm"].to_numpy()
    base_d = table["d_rapm"].to_numpy()
    rng = np.random.default_rng(0)
    draws_o = base_o + spread * rng.normal(size=(50, len(players)))
    draws_d = base_d + spread * rng.normal(size=(50, len(players)))
    return projection.project_teams(
        shares,
        table,
        LEVEL,
        HOME,
        draws_o,
        draws_d,
        players,
        {"ortg": noise, "drtg": noise, "net": noise},
        seed=seed,
    )


def test_team_ratings_basic() -> None:
    stints, _ = _planted_stints()
    tr = projection.team_ratings(stints).set_index("team_id")
    sub = stints[stints["home_team_id"] == 1]
    assert tr.loc[1, "games"] == 4
    assert tr.loc[1, "ortg"] == pytest.approx(
        100
        * (sub["home_pts"].sum() + stints.loc[stints["away_team_id"] == 1, "away_pts"].sum())
        / (sub["home_poss"].sum() + stints.loc[stints["away_team_id"] == 1, "away_poss"].sum())
    )
    assert tr.loc[1, "net"] == pytest.approx(tr.loc[1, "ortg"] - tr.loc[1, "drtg"])
    assert tr.loc[1, "drtg"] == pytest.approx(tr.loc[2, "ortg"])


def test_shares_sum_to_five_per_side() -> None:
    stints, _ = _planted_stints()
    sh = projection.oncourt_shares(stints)
    tot = sh.groupby(["season", "team_id"])[["share_o", "share_d"]].sum()
    assert np.allclose(tot.to_numpy(), 5.0)


def test_aggregation_identity() -> None:
    stints, table = _planted_stints()
    proj = _project(stints, table).set_index("team_id")
    act = projection.team_ratings(stints).set_index("team_id")
    # Two equal-weight teams: the league-average opponent is the mean of the two teams, so the
    # projected net is half the actual (O_A + D_A) - (O_B + D_B) gap. Actual net is exactly 2x.
    for me in (1, 2):
        assert act.loc[me, "net"] == pytest.approx(2 * proj.loc[me, "net_hat"], abs=1e-9)
    assert (proj["ortg_hat"] - proj["drtg_hat"]).to_numpy() == pytest.approx(
        proj["net_hat"].to_numpy()
    )
    # No spread and no noise: the interval collapses onto the point.
    assert (proj["ortg_hi"] - proj["ortg_lo"]).abs().max() < 1e-9


def test_weighted_mean_net_is_zero_per_season() -> None:
    stints, table = _planted_stints()
    second = stints.copy()
    second["season"] = "2021-22"
    second["home_p1"] = stints["home_p2"]  # different minutes in the second season
    both = pd.concat([stints, second], ignore_index=True)
    proj = _project(both, table, spread=0.7, noise=1.0)
    tr = projection.team_ratings(both)[["season", "team_id", "poss_o"]]
    m = proj.merge(tr, on=["season", "team_id"])
    for _, g in m.groupby("season"):
        assert np.average(g["net_hat"], weights=g["poss_o"]) == pytest.approx(0.0, abs=1e-9)


def test_unseen_player_contributes_zero_and_is_reported() -> None:
    stints, table = _planted_stints()
    full = _project(stints, table).set_index("team_id")
    dropped = int(table["player_id"].iloc[0])
    short = table[table["player_id"] != dropped]
    part = _project(stints, short).set_index("team_id")
    sh = projection.oncourt_shares(stints)
    row = sh[sh["player_id"] == dropped].iloc[0]
    team = int(row["team_id"])
    assert part.loc[team, "unseen_share_o"] == pytest.approx(row["share_o"] / 5)
    assert part.loc[team, "unseen_share_d"] == pytest.approx(row["share_d"] / 5)
    assert full.loc[team, "unseen_share_o"] == 0.0
    # Unseen means exactly "effects of zero", never any other imputation.
    zeroed = table.copy()
    zeroed.loc[zeroed["player_id"] == dropped, ["o_rapm", "d_rapm"]] = 0.0
    ref = _project(stints, zeroed).set_index("team_id")
    cols = ["ortg_hat", "drtg_hat", "net_hat"]
    pd.testing.assert_frame_equal(part[cols], ref[cols])


def test_nan_draw_uses_point_estimate() -> None:
    stints, table = _planted_stints()
    shares = projection.oncourt_shares(stints)
    players = list(table["player_id"])
    b = 10
    draws_o = np.tile(table["o_rapm"].to_numpy(), (b, 1))
    draws_d = np.tile(table["d_rapm"].to_numpy(), (b, 1))
    draws_o[:, 0] = np.nan
    draws_d[3, 1] = np.nan
    noise = {"ortg": 0.0, "drtg": 0.0, "net": 0.0}
    got = projection.project_teams(shares, table, LEVEL, HOME, draws_o, draws_d, players, noise)
    ref = _project(stints, table)
    cols = [c for c in ref.columns if c.startswith(("ortg", "drtg", "net"))]
    pd.testing.assert_frame_equal(got[cols], ref[cols])


def test_interval_widens_with_spread_and_noise() -> None:
    stints, table = _planted_stints()
    narrow = _project(stints, table, spread=0.1)
    wide = _project(stints, table, spread=1.0)
    noisy = _project(stints, table, spread=0.1, noise=2.0)
    w = lambda d: (d["net_hi"] - d["net_lo"]).to_numpy()  # noqa: E731
    assert (w(wide) > w(narrow)).all()
    assert (w(noisy) > w(narrow)).all()
    assert (wide["ortg_lo"] <= wide["ortg_hat"]).all() and (
        wide["ortg_hat"] <= wide["ortg_hi"]
    ).all()


def test_same_seed_identical_and_seed_matters() -> None:
    stints, table = _planted_stints()
    a = _project(stints, table, spread=0.5, noise=1.0, seed=1)
    b = _project(stints, table, spread=0.5, noise=1.0, seed=1)
    c = _project(stints, table, spread=0.5, noise=1.0, seed=2)
    pd.testing.assert_frame_equal(a, b)
    assert not np.allclose(a["net_lo"], c["net_lo"])


def _game_stints(
    rng: np.random.Generator, sigma: float, n_teams: int, n_games: int
) -> pd.DataFrame:
    rows = []
    for t in range(n_teams):
        for g in range(n_games):
            opp = (t + 1 + g % (n_teams - 1)) % n_teams
            rows.append(
                {
                    "game_id": t * 1000 + g,
                    "stint": 0,
                    "home_team_id": t,
                    "away_team_id": opp,
                    "home_poss": 100,
                    "away_poss": 100,
                    "home_pts": 110 + sigma * rng.normal(),
                    "away_pts": 105 + sigma * rng.normal(),
                    "season": "2020-21",
                }
            )
    return pd.DataFrame(rows)


def test_noise_sd_zero_for_constant_team() -> None:
    stints = _game_stints(np.random.default_rng(0), 0.0, 6, 10)
    stints["away_pts"] = stints["home_pts"]  # same rating home and away: no game variation
    sd = projection.rating_noise_sd(stints)
    assert sd == {"ortg": 0.0, "drtg": 0.0, "net": 0.0}


def test_noise_sd_recovers_sampling_sd_of_season_rating() -> None:
    sigma, n_teams, n_games = 8.0, 20, 30
    sd = projection.rating_noise_sd(_game_stints(np.random.default_rng(3), sigma, n_teams, n_games))
    games = 2 * n_games  # each team is home n_games times and away n_games times
    assert sd["ortg"] == pytest.approx(sigma / np.sqrt(games), rel=0.1)
    assert sd["drtg"] == pytest.approx(sigma / np.sqrt(games), rel=0.1)
    assert sd["net"] == pytest.approx(np.sqrt(2) * sigma / np.sqrt(games), rel=0.1)


def _frame(season: str, ortg: list[float], drtg: list[float]) -> pd.DataFrame:
    o, d = np.array(ortg), np.array(drtg)
    return pd.DataFrame(
        {"season": season, "team_id": [1, 2, 3], "ortg": o, "drtg": d, "net": o - d}
    )


def test_validate_projection_hand_computed() -> None:
    # Net only: set drtg = 0 so ortg == net.
    zero = [0.0, 0.0, 0.0]
    actual = pd.concat(
        [_frame("s1", [0, 2, 4], zero), _frame("s2", [1, 1, 1], zero)], ignore_index=True
    )
    base = pd.concat(
        [_frame("s1", [0, 0, 0], zero), _frame("s2", [1, 2, 3], zero)], ignore_index=True
    )
    model = pd.concat([_frame("s1", [1, 2, 2], zero), _frame("s2", [2, 1, 0], zero)])
    proj = model.rename(columns={c: f"{c}_hat" for c in ("ortg", "drtg", "net")})
    for r in ("ortg", "drtg", "net"):
        proj[f"{r}_lo"] = proj[f"{r}_hat"] - 1.5
        proj[f"{r}_hi"] = proj[f"{r}_hat"] + 1.5
    out = projection.validate_projection(proj, actual, {"last": base})

    def pick(season: str, rating: str, predictor: str) -> pd.Series:
        m = (
            (out["target_season"] == season)
            & (out["rating"] == rating)
            & (out["predictor"] == predictor)
        )
        assert m.sum() == 1
        return out[m].iloc[0]

    m1 = pick("s1", "net", "model")
    assert m1["rmse"] == pytest.approx(np.sqrt(5 / 3))
    assert m1["n"] == 3
    # actual s1 net [0,2,4] vs model [1,2,2]: errors 1,0,-2; coverage band +-1.5 hits 2 of 3
    assert m1["coverage"] == pytest.approx(2 / 3)
    b1 = pick("s1", "net", "last")
    assert b1["rmse"] == pytest.approx(np.sqrt(20 / 3))
    assert b1["mse_diff"] == pytest.approx(5.0)
    assert b1["se"] == pytest.approx(np.sqrt(1.5 * 86) / 3)
    assert b1["z"] == pytest.approx(5.0 / (np.sqrt(1.5 * 86) / 3))
    assert np.isnan(b1["coverage"])
    both = pick("both", "net", "last")
    assert both["n"] == 6
    assert both["mse_diff"] == pytest.approx(3.0)
    assert both["se"] == pytest.approx(np.sqrt(1.5 * 146) / 6)
    # Centred: actual s1 [0,2,4] -> [-2,0,2]; model [1,2,2] -> [-2/3,1/3,1/3]; sq err
    c = pick("s1", "ortg_c", "model")
    exp = np.sqrt(np.mean((np.array([-2 / 3, 1 / 3, 1 / 3]) - np.array([-2, 0, 2])) ** 2))
    assert c["rmse"] == pytest.approx(exp)
    assert np.isnan(c["coverage"])
    assert pick("s1", "net", "model")["mse_diff"] == 0.0


def test_validate_only_scores_common_teams() -> None:
    zero = [0.0, 0.0, 0.0]
    actual = _frame("s1", [0, 2, 4], zero)
    model = _frame("s1", [1, 2, 2], zero)
    proj = model.rename(columns={c: f"{c}_hat" for c in ("ortg", "drtg", "net")})
    for r in ("ortg", "drtg", "net"):
        proj[f"{r}_lo"] = proj[f"{r}_hat"] - 1
        proj[f"{r}_hi"] = proj[f"{r}_hat"] + 1
    base = _frame("s1", [0, 0, 0], zero).iloc[:2]
    out = projection.validate_projection(proj, actual, {"last": base})
    row = out[
        (out["rating"] == "net") & (out["predictor"] == "last") & (out["target_season"] == "s1")
    ]
    assert int(row["n"].iloc[0]) == 2
