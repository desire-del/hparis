# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Run MLAR-0 (hparis.mlar): views, factor weights, diagnostics and one candidate file.

    make mlar0        # needs `make preprocess` and `make submissions3`; ~5 min, ~8 GB RAM

- Weights are estimated on the train speeches, applied to the test speeches.
- Diagnostics (aggregates only, never text) go to reports/mlar0_diagnostics.md.
- The candidate is calibrated exactly like the textlex submission (mean and std of the raw
  NRC mean on test speeches with NRC words) -> submissions/mlar0_<stamp>.csv (gitignored).
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from hparis import config
from hparis.data import load
from hparis.evaluate import calibrate
from hparis.mlar import AXES, NEEDED_COLS, combine, fit_weights, glove_axes, linguistic_views

ID = config.ID_COL
REPORT = config.ROOT / "reports" / "mlar0_diagnostics.md"
N_BOOT, BOOT_SIZE = 30, 150_000


def fmt(x) -> str:
    return "—" if x is None else " / ".join(f"{v:.2f}" for v in x)


def main() -> None:
    cols = [*NEEDED_COLS, "nrc_no_hit", "nrc_V_mean", "nrc_A_mean"]
    train, test = load(config.TRAIN_PREP, columns=cols), load(config.TEST_PREP, columns=cols)
    both = pd.concat([train, test], ignore_index=True)
    is_train = np.r_[np.ones(len(train), bool), np.zeros(len(test), bool)]

    lex = pd.read_parquet(config.DATA_PROCESSED / "textlex_scores.parquet")
    lex = lex.set_index(ID).loc[both[ID]]
    views = pd.DataFrame({"F1_V": lex[AXES["V"]].to_numpy(), "F1_A": lex[AXES["A"]].to_numpy()},
                         index=both.index)
    views = views.join(glove_axes(both)).join(linguistic_views(both))
    pd.concat([both[[ID, "source", "lang"]], views], axis=1).to_parquet(
        config.DATA_PROCESSED / "mlar0_views.parquet", index=False)

    tr = both[is_train]
    fit = fit_weights(views[is_train], tr["log_n_words"], tr["lang"])
    by_source = fit_weights(views[is_train], tr["log_n_words"], tr["source"])

    rng = np.random.default_rng(config.SEED)
    boot = {key: [] for key in fit}
    for _ in range(N_BOOT):
        idx = rng.choice(np.flatnonzero(is_train), BOOT_SIZE, replace=False)
        b = fit_weights(views.loc[idx], both.loc[idx, "log_n_words"], both.loc[idx, "lang"])
        for key, f in b.items():
            boot[key].append(np.full(3, np.nan) if f["weights"] is None else f["weights"])

    te = both[~is_train]
    combo = combine(views[~is_train], te["lang"], fit)
    has_words = te["nrc_no_hit"] == 0
    cal = {}
    for axis, target in AXES.items():
        ref = te.loc[has_words, f"nrc_{axis}_mean"]
        cal[target] = calibrate(combo[target].to_numpy(), ref.mean(), ref.std(ddof=0))

    lines = ["# MLAR-0 : diagnostics", "",
             f"*Généré par `make mlar0` le {datetime.now():%d/%m %H:%M}. Agrégats uniquement.*", "",
             "## Poids estimés sur le train (corrélations entre familles, longueur retirée)", "",
             ("| Axe | Langue | corr F1-F2 / F1-F3 / F2-F3 | Saturations F1 / F2 / F3 "
              "| Poids F1 / F2 / F3 | Poids bootstrap (5e-95e pct) | % bootstrap sans facteur |"),
             "|---|---|---|---|---|---|---|"]
    for key, f in fit.items():
        w = np.array(boot[key])
        ok = ~np.isnan(w).any(axis=1)
        q = (" ; ".join(f"{lo:.2f}-{hi:.2f}" for lo, hi in
                        zip(np.percentile(w[ok], 5, axis=0), np.percentile(w[ok], 95, axis=0)))
             if ok.any() else "—")
        lines.append(f"| {key[0]} | {key[1]} | {fmt(f['corr'])} | {fmt(f['loadings'])} | "
                     f"{fmt(f['weights'])} | {q} | {100 * (~ok).mean():.0f} % |")
    lines += ["", "## Stabilité par parlement (estimation séparée)", "",
              "| Axe | Parlement | corr F1-F2 / F1-F3 / F2-F3 | Poids F1 / F2 / F3 |", "|---|---|---|---|"]
    for key, f in by_source.items():
        lines.append(f"| {key[0]} | {key[1]} | {fmt(f['corr'])} | {fmt(f['weights'])} |")
    lines += ["", "## Écart avec textlex sur le test", "",
              "| Axe | Langue | corr(MLAR-0, textlex) |", "|---|---|---|"]
    for axis, target in AXES.items():
        for lg in sorted(te["lang"].unique()):
            m = (te["lang"] == lg).to_numpy()
            r = np.corrcoef(combo[target].to_numpy()[m], views.loc[~is_train, f"F1_{axis}"].to_numpy()[m])[0, 1]
            lines.append(f"| {axis} | {lg} | {r:.3f} |")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    template = pd.read_csv(config.SUBMISSION_TEMPLATE, usecols=[ID])
    sub = pd.DataFrame({ID: te[ID].to_numpy(), **cal})
    assert (sub[ID].to_numpy() == template[ID].to_numpy()).all(), "ids differ from template"
    assert sub[config.TARGETS].notna().all().all(), "missing predictions"
    path = config.SUBMISSIONS_DIR / f"mlar0_{datetime.now():%Y%m%d_%H%M}.csv"
    sub.to_csv(path, index=False)
    print(f"\n-> {path.relative_to(config.ROOT)} ({len(sub):,} rows) | "
          f"{REPORT.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
