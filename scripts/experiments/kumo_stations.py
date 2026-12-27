"""Week 7.4, extra: do NVIDIA Kumo Tabular and XGBoost rely on the same stations?

All columns of one station are shuffled together between the parts of a block, and the fall in
PR-AUC is measured, for Kumo with 100 columns (large, draw 0) and for XGBoost with 100 columns on
the same parts with the same shuffles. To save time: every failure and 14,000 random passes per
block, passes weighted up to their real number, one shuffle per station. The route flag and the
total count belong to no single station, and S32, S33 and the flag carry the same information, so
these are shown but not ranked.

Fixed before any evaluation part was scored (docs/foundation_model_plan.md). It describes the
models, not causes, and does not change the go or no-go. Test split never read. Writes
docs/results/foundation_model_stations.md.

Usage:
    uv run python scripts/experiments/kumo_stations.py prepare      # about 1 minute
    uv run --script scripts/experiments/kumo_score.py stations      # graphics card
    uv run python scripts/experiments/kumo_stations.py report
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.features.stations import FLAG_GROUP, TOTAL_GROUP, column_group
from src.model.working_model import fit
from src.my_dirs import PARQUET, RESULTS
from src.research.reporting import md_table

KUMO = PARQUET / "kumo"
PASSES = 14_000
ROUTE = "L3_S32, L3_S33 and route flag"
NOT_RANKED = (FLAG_GROUP, TOTAL_GROUP, ROUTE)


def groups_of(columns: list[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for c in columns:
        groups.setdefault(column_group(c)[0], []).append(c)
    groups[ROUTE] = [c for g in ("L3_S32", "L3_S33", FLAG_GROUP) for c in groups.get(g, [])]
    return groups


def prepare() -> None:
    for k in range(1, 5):
        folder = KUMO / f"fold_{k}"
        pool = pd.read_parquet(folder / "pool.parquet")
        query = pd.read_parquet(folder / "query.parquet")
        scores = pd.read_parquet(folder / "scores.parquet")
        y, rng = scores.Response.to_numpy(), np.random.default_rng(k)
        failures, passes = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        rows = np.sort(np.concatenate([failures, rng.choice(passes, PASSES, replace=False)]))
        x = query.iloc[rows].reset_index(drop=True)
        tables = {"nothing": x}
        for name, columns in groups_of(list(x.columns)).items():
            order = rng.permutation(len(x))
            tables[name] = x.assign(**{c: x[c].iloc[order].array for c in columns})
        model = fit(pool.drop(columns="Response"), pool.Response.to_numpy())
        p = {name: model.predict(t) for name, t in tables.items()}
        gap = np.abs(p["nothing"] - scores.xgb_100.to_numpy()[rows]).max()
        if gap > 1e-6:
            raise ValueError(
                f"fold {k}: XGBoost with 100 columns differs from the saved scores by {gap:.1e}"
            )
        pd.concat(tables.values(), ignore_index=True).to_parquet(
            folder / "stations_query.parquet", index=False
        )
        weight = np.where(y[rows] == 1, 1.0, len(passes) / PASSES)
        np.savez(
            folder / "stations.npz",
            names=list(tables), y=y[rows], weight=weight, xgb=np.stack(list(p.values())),
        )  # fmt: skip
        print(f"fold {k}: {len(rows):,} parts, {len(tables) - 1} groups", flush=True)


def falls(k: int) -> pd.DataFrame:
    """Fall in PR-AUC per group and model in block ``k``; row ``nothing`` is the PR-AUC itself."""
    folder = KUMO / f"fold_{k}"
    d = np.load(folder / "stations.npz")
    kumo = np.load(folder / "stations_kumo.npz")["p"].reshape(d["xgb"].shape)
    out = {}
    for model, p in (("Kumo", kumo), ("XGB", d["xgb"])):
        ap = np.array([average_precision_score(d["y"], v, sample_weight=d["weight"]) for v in p])
        out[model] = np.concatenate([ap[:1], ap[0] - ap[1:]])
    return pd.DataFrame(out, index=d["names"])


def report() -> None:
    each = [falls(k) for k in range(1, 5)]
    table = pd.concat(each, keys=range(1, 5), names=["block", "group"]).reset_index()
    wide = table.pivot(index="group", columns="block", values=["Kumo", "XGB"])
    # a station whose columns are not among the 100 of a fold is not used there: a fall of 0
    used = wide["Kumo"].notna().sum(axis=1)
    wide = wide.fillna(0.0)
    base = wide.loc["nothing"]
    wide = wide.drop(index="nothing")
    mean = pd.DataFrame({m: wide[m].mean(axis=1) for m in ("Kumo", "XGB")})
    ranked = mean.drop(index=[g for g in NOT_RANKED if g in mean.index])
    rank = ranked.rank(ascending=False, method="first").astype(int)
    order = [*ranked.sort_values("XGB", ascending=False).index[:12]]
    order += [g for g in ranked.sort_values("Kumo", ascending=False).index[:12] if g not in order]
    order += [g for g in NOT_RANKED if g in mean.index]
    rows = [
        {
            "station": g,
            "rank, Kumo": rank.Kumo.get(g, ""),
            "rank, XGB": rank.XGB.get(g, ""),
            "fall, Kumo (mean)": f"{mean.Kumo[g]:.4f}",
            "fall, XGB (mean)": f"{mean.XGB[g]:.4f}",
            "Kumo per block": ", ".join(f"{v:.4f}" for v in wide["Kumo"].loc[g]),
            "XGB per block": ", ".join(f"{v:.4f}" for v in wide["XGB"].loc[g]),
            "folds with this station": used[g],
        }
        for g in order
    ]
    top = {m: set(ranked[m].nlargest(5).index) for m in ("Kumo", "XGB")}
    text = [
        "# Do Kumo Tabular and XGBoost rely on the same stations? (week 7.4, extra)",
        "",
        "Generated by `scripts/experiments/kumo_stations.py`. All columns of a station are "
        "shuffled together between the parts of a block; the number is the fall in PR-AUC. Same "
        f"parts and shuffles for both models: every failure and {PASSES:,} passes per block, "
        "passes weighted up. Kumo is the large model with one draw. Test split not read.",
        "",
        "PR-AUC before shuffling, blocks 1 to 4: Kumo "
        f"{', '.join(f'{v:.4f}' for v in base['Kumo'])}; XGBoost with 100 columns "
        f"{', '.join(f'{v:.4f}' for v in base['XGB'])}.",
        "",
        md_table(pd.DataFrame(rows)),
        "",
        f"Shared among the five most important stations: {len(top['Kumo'] & top['XGB'])} of 5 "
        f"({', '.join(sorted(top['Kumo'] & top['XGB']))}).",
        "",
        "In block 3 the single Kumo draw ranks poorly before any shuffling, so its falls there say "
        "little. It catches as many failures in the riskiest 1% as XGBoost with 100 columns, but "
        "most of the other "
        "parts there visited L1_S24, whose burst of failures came earlier. Read blocks 1, 2 and 4.",
        "",
        "One shuffle per station and a sample of the passes, so small falls are noise. A station "
        "can look unimportant because another one carries the same information. The columns were "
        "chosen by XGBoost. This describes the models, not the causes of failures.",
    ]
    (RESULTS / "foundation_model_stations.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["prepare", "report"])
    {"prepare": prepare, "report": report}[ap.parse_args().what]()


if __name__ == "__main__":
    main()
