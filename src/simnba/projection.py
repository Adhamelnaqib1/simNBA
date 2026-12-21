"""Team projection (G): project a team's ORtg/DRtg from its actual on-court minutes.

Player effects come from the pooled RAPM (O positive and D positive are good). A team's
projected rating is the season level plus half the home term plus the possession-weighted sum of
its players' effects. This is a conditional test of the player model: minutes are the actual
held-out ones, not a forecast. Pure functions on DataFrames and arrays; no IO.

Data tiers: play-by-play stints only (derived from PlayByPlayV3).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd

from simnba.factor_validation import _clustered_se

FloatArray = npt.NDArray[np.float64]

_RATINGS = ("ortg", "drtg", "net")
_SIDES = (("home", "away"), ("away", "home"))


def _team_games(stints: pd.DataFrame) -> pd.DataFrame:
    """One row per stint and team: points and possessions scored (o) and allowed (d)."""
    parts = []
    for me, other in _SIDES:
        parts.append(
            pd.DataFrame(
                {
                    "season": stints["season"].to_numpy(),
                    "game_id": stints["game_id"].to_numpy(),
                    "team_id": stints[f"{me}_team_id"].to_numpy(),
                    "pts_o": stints[f"{me}_pts"].to_numpy(dtype="float64"),
                    "poss_o": stints[f"{me}_poss"].to_numpy(dtype="float64"),
                    "pts_d": stints[f"{other}_pts"].to_numpy(dtype="float64"),
                    "poss_d": stints[f"{other}_poss"].to_numpy(dtype="float64"),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def team_ratings(stints: pd.DataFrame) -> pd.DataFrame:
    """Actual team-season ratings per 100 possessions, from the stint table.

    Columns: season, team_id, poss_o, pts_o, poss_d, pts_d, ortg, drtg, net, games.
    """
    tg = _team_games(stints)
    keys = ["season", "team_id"]
    out = tg.groupby(keys)[["poss_o", "pts_o", "poss_d", "pts_d"]].sum()
    out["games"] = tg.groupby(keys)["game_id"].nunique()
    out["ortg"] = 100.0 * out["pts_o"] / out["poss_o"]
    out["drtg"] = 100.0 * out["pts_d"] / out["poss_d"]
    out["net"] = out["ortg"] - out["drtg"]
    return out.reset_index()[
        [*keys, "poss_o", "pts_o", "poss_d", "pts_d", "ortg", "drtg", "net", "games"]
    ]


def oncourt_shares(stints: pd.DataFrame) -> pd.DataFrame:
    """Each player's share of his team's offensive and defensive possessions on court.

    ``share_o`` is the player's on-court offence possessions over the team's; ``share_d``
    likewise for defence. Shares sum to 5 per team-season and side. Columns: season, team_id,
    player_id, share_o, share_d, team_poss_o, team_poss_d (the team-season totals, used by
    ``project_teams`` to weight the league-average opponent).
    """
    parts = []
    for me, other in _SIDES:
        for i in range(1, 6):
            parts.append(
                pd.DataFrame(
                    {
                        "season": stints["season"].to_numpy(),
                        "team_id": stints[f"{me}_team_id"].to_numpy(),
                        "player_id": stints[f"{me}_p{i}"].to_numpy(),
                        "poss_o": stints[f"{me}_poss"].to_numpy(dtype="float64"),
                        "poss_d": stints[f"{other}_poss"].to_numpy(dtype="float64"),
                    }
                )
            )
    keys = ["season", "team_id"]
    on = pd.concat(parts, ignore_index=True).groupby([*keys, "player_id"], as_index=False).sum()
    tot = team_ratings(stints)[[*keys, "poss_o", "poss_d"]].rename(
        columns={"poss_o": "t_o", "poss_d": "t_d"}
    )
    on = on.merge(tot, on=keys, how="left")
    on["share_o"] = on["poss_o"] / on["t_o"]
    on["share_d"] = on["poss_d"] / on["t_d"]
    on = on.rename(columns={"t_o": "team_poss_o", "t_d": "team_poss_d"})
    return on[[*keys, "player_id", "share_o", "share_d", "team_poss_o", "team_poss_d"]]


def rating_noise_sd(stints: pd.DataFrame) -> dict[str, float]:
    """Sampling sd of a team-season rating that comes from game-to-game variation.

    For each team-season the variance of its per-game ratings (ddof=1) over its number of
    games; sigma^2 is the mean over team-seasons. Keys ``ortg``, ``drtg``, ``net``. Games with
    no possessions on a side are dropped. Pass training seasons only.
    """
    tg = _team_games(stints).groupby(["season", "team_id", "game_id"], as_index=False).sum()
    tg = tg[(tg["poss_o"] > 0) & (tg["poss_d"] > 0)]
    tg["ortg"] = 100.0 * tg["pts_o"] / tg["poss_o"]
    tg["drtg"] = 100.0 * tg["pts_d"] / tg["poss_d"]
    tg["net"] = tg["ortg"] - tg["drtg"]
    g = tg.groupby(["season", "team_id"])
    n = g["game_id"].count()
    out: dict[str, float] = {}
    for r in _RATINGS:
        var = (g[r].var(ddof=1) / n)[n >= 2]
        out[r] = float(np.sqrt(var.mean()))
    return out


def _effects(
    players: Sequence[int],
    point: Mapping[int, float],
    draws: FloatArray,
    draw_players: Sequence[int],
) -> FloatArray:
    """B x len(players) effects: draws (NaN -> point estimate), else the point; 0 if unseen."""
    b = draws.shape[0]
    col = {int(p): j for j, p in enumerate(draw_players)}
    out = np.zeros((b, len(players)))
    for k, p in enumerate(players):
        if p not in point:
            continue  # unseen by the RAPM: ridge prior, contributes 0
        out[:, k] = point[p]
        if p in col:
            d = draws[:, col[p]]
            out[:, k] = np.where(np.isnan(d), point[p], d)
    return out


def project_teams(
    shares: pd.DataFrame,
    rapm_table: pd.DataFrame,
    level: float,
    home: float,
    draws_o: FloatArray,
    draws_d: FloatArray,
    draw_players: Sequence[int],
    noise_sd: Mapping[str, float],
    *,
    seed: int = 42,
) -> pd.DataFrame:
    """Project team-season ORtg, DRtg and net from on-court shares and RAPM effects.

    With O_T = sum(share_o * o_rapm) and D_T = sum(share_d * d_rapm), and O-bar / D-bar their
    means over the season's teams weighted by team offensive / defensive possessions (the
    ``team_poss_*`` columns of ``oncourt_shares``), each team faces a league-average opponent:
    ``ortg_hat = level + home/2 + O_T - D-bar``, ``drtg_hat = level + home/2 + O-bar - D_T``,
    ``net_hat = ortg_hat - drtg_hat``
    (exactly: the ``team_poss_o``-weighted mean ortg_hat equals the ``team_poss_d``-weighted
    mean drtg_hat in each season; net averages 0 only when both weightings coincide). O-bar and
    D-bar are recomputed inside every draw. A player missing from ``rapm_table`` contributes 0
    (the ridge prior); ``unseen_share_o/_d`` are the unseen on-court shares / 5 (0 to 1).

    ``draws_o`` / ``draws_d`` are B x len(draw_players) bootstrap draws of the o/d effects; NaN
    means the player was absent from that draw and his point estimate is used. For each draw the
    team sums are computed and independent N(0, noise_sd[r]^2) game noise is added to each
    rating (rng seeded by ``seed``). ``<r>_lo`` / ``<r>_hi`` are the 2.5 / 97.5 percentiles over
    draws: marginal intervals per rating (no joint region is implied).
    """
    for name, frame, need in (
        ("shares", shares, ("season", "team_id", "player_id", "share_o", "share_d")),
        ("shares", shares, ("team_poss_o", "team_poss_d")),
        ("rapm_table", rapm_table, ("player_id", "o_rapm", "d_rapm")),
    ):
        missing = [c for c in need if c not in frame.columns]
        if missing:
            raise ValueError(f"{name} is missing required columns: {missing}")
    keys = ["season", "team_id"]
    sh_o = shares.pivot_table(index=keys, columns="player_id", values="share_o", fill_value=0.0)
    sh_d = shares.pivot_table(index=keys, columns="player_id", values="share_d", fill_value=0.0)
    players = [int(str(p)) for p in sh_o.columns]
    table = rapm_table.set_index("player_id")
    point_o = {int(i): float(v) for i, v in zip(table.index, table["o_rapm"], strict=True)}
    point_d = {int(i): float(v) for i, v in zip(table.index, table["d_rapm"], strict=True)}
    eff_o = _effects(players, point_o, draws_o, draw_players)
    eff_d = _effects(players, point_d, draws_d, draw_players)
    base = level + home / 2.0
    so, sd = sh_o.to_numpy(), sh_d.to_numpy()
    tp = shares.drop_duplicates(keys).set_index(keys).loc[sh_o.index]
    w_o = tp["team_poss_o"].to_numpy(dtype="float64")
    w_d = tp["team_poss_d"].to_numpy(dtype="float64")
    season = sh_o.index.get_level_values("season").to_numpy()

    def vs_league(team_sum: FloatArray, w: FloatArray) -> FloatArray:
        """Possession-weighted mean of ``team_sum`` (rows are draws) within each season."""
        mean = np.zeros_like(team_sum)
        for s_ in np.unique(season):
            cols = season == s_
            mean[:, cols] = (team_sum[:, cols] @ w[cols] / w[cols].sum())[:, None]
        return mean

    def ratings(o_eff: FloatArray, d_eff: FloatArray) -> dict[str, FloatArray]:
        o_t, d_t = o_eff @ so.T, d_eff @ sd.T  # rows: draws, columns: teams
        ortg = base + o_t - vs_league(d_t, w_d)
        drtg = base + vs_league(o_t, w_o) - d_t
        return {"ortg": ortg, "drtg": drtg, "net": ortg - drtg}

    sims = ratings(eff_o, eff_d)
    p_o = np.array([point_o.get(p, 0.0) for p in players])[None, :]
    p_d = np.array([point_d.get(p, 0.0) for p in players])[None, :]
    hat = {r: v[0] for r, v in ratings(p_o, p_d).items()}

    rng = np.random.default_rng(seed)
    out = sh_o.index.to_frame(index=False)
    for r in _RATINGS:
        noisy = sims[r] + rng.normal(0.0, noise_sd[r], size=sims[r].shape)
        out[f"{r}_hat"] = hat[r]
        out[f"{r}_lo"] = np.percentile(noisy, 2.5, axis=0)
        out[f"{r}_hi"] = np.percentile(noisy, 97.5, axis=0)
    seen = np.array([p in point_o for p in players])
    out["unseen_share_o"] = so[:, ~seen].sum(axis=1) / 5.0
    out["unseen_share_d"] = sd[:, ~seen].sum(axis=1) / 5.0
    cols = ["season", "team_id"]
    for r in _RATINGS:
        cols += [f"{r}_hat", f"{r}_lo", f"{r}_hi"]
    return out[[*cols, "unseen_share_o", "unseen_share_d"]]


def _centre(df: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        out[c] = out[c] - out.groupby("season")[c].transform("mean")
    return out


def _score_row(
    season: str,
    rating: str,
    predictor: str,
    sq: FloatArray,
    diff: FloatArray | None,
    teams: npt.NDArray[np.int64],
    coverage: float,
) -> dict[str, object]:
    mse_diff = float("nan") if diff is None else float(diff.mean())
    se = float("nan") if diff is None else _clustered_se(diff, teams)
    return {
        "target_season": season,
        "rating": rating,
        "predictor": predictor,
        "rmse": float(np.sqrt(sq.mean())),
        "n": len(sq),
        "mse_diff": 0.0 if predictor == "model" else mse_diff,
        "se": se,
        "z": mse_diff / se if se == se and se > 0 else float("nan"),
        "coverage": coverage,
    }


def validate_projection(
    proj: pd.DataFrame, actual: pd.DataFrame, baselines: Mapping[str, pd.DataFrame]
) -> pd.DataFrame:
    """Score the projection and each baseline against actual ratings, per season and pooled.

    ``actual`` and each baseline carry season, team_id, ortg, drtg, net (a baseline row's season
    is the target season it predicts). Rows: ``target_season`` each season plus "both";
    ``rating`` in ortg, drtg, net, ortg_c, drtg_c (``_c`` = minus the season mean over the scored
    teams, separately for predictions and actuals); ``predictor`` model or a baseline name.

    A baseline row scores only teams present in model, actual and that baseline. The model row
    scores teams present in model and actual. ``mse_diff`` is predictor MSE minus model MSE
    (positive = model better) on the baseline's teams, ``se`` its team-clustered SE (rows of
    one team across seasons share a cluster), ``z`` = mse_diff / se. ``coverage`` (model,
    uncentred ratings) is the share of actuals inside [lo, hi].
    """
    keys = ["season", "team_id"]
    model = proj.rename(columns={f"{r}_hat": f"{r}_m" for r in _RATINGS})
    model = model[
        [*keys, *[f"{r}_m" for r in _RATINGS]]
        + [str(c) for c in proj if str(c).endswith(("_lo", "_hi"))]
    ]
    act = actual[[*keys, *_RATINGS]].rename(columns={r: f"{r}_a" for r in _RATINGS})
    base_m = model.merge(act, on=keys)
    ratings = [*_RATINGS, "ortg_c", "drtg_c"]
    rows: list[dict[str, object]] = []

    def scored(df: pd.DataFrame, rating: str, suffix: str) -> FloatArray:
        col = rating.removesuffix("_c")
        return df[f"{col}_{suffix}"].to_numpy(dtype="float64")

    def centred(df: pd.DataFrame) -> pd.DataFrame:
        cols = [f"{r}_{s}" for r in ("ortg", "drtg") for s in ("m", "a", "b")]
        return _centre(df, [c for c in cols if c in df])

    def add(season: str, df: pd.DataFrame, name: str) -> None:
        sub = df if season == "both" else df[df["season"] == season]
        if sub.empty:
            return
        for rating in ratings:
            cen = centred(sub) if rating.endswith("_c") else sub
            a, m = scored(cen, rating, "a"), scored(cen, rating, "m")
            sq_m = (m - a) ** 2
            teams = sub["team_id"].to_numpy()
            if name == "model":
                inside = (
                    (a >= sub[f"{rating}_lo"]) & (a <= sub[f"{rating}_hi"])
                    if not rating.endswith("_c")
                    else None
                )
                cov = float(np.mean(inside)) if inside is not None else float("nan")
                rows.append(_score_row(season, rating, name, sq_m, None, teams, cov))
            else:
                b = scored(cen, rating, "b")
                sq_b = (b - a) ** 2
                rows.append(
                    _score_row(season, rating, name, sq_b, sq_b - sq_m, teams, float("nan"))
                )

    seasons = sorted(act["season"].unique())
    for season in [*seasons, "both"]:
        add(season, base_m, "model")
    for name, bl in baselines.items():
        b = bl[[*keys, *_RATINGS]].rename(columns={r: f"{r}_b" for r in _RATINGS})
        common = base_m.merge(b, on=keys)
        for season in [*seasons, "both"]:
            add(season, common, name)
    out = pd.DataFrame(rows)
    out["_ord"] = out["predictor"].ne("model").astype(int)
    out = out.sort_values(["target_season", "_ord"], kind="stable").drop(columns="_ord")
    return out.reset_index(drop=True)
