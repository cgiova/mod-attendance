"""Post-hoc endpoint contrasts from frozen validation and internal-test observations."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import paths, statistical_evaluation as se
from .xai_faithfulness import gain_window, persample_gains
from .xai_subset import verify_snapshot

ENDPOINTS = {
    "fixed_scaling": ("a0p125", "a0p875"),
    "learnable_scaling": ("init_a0p100", "init_a0p900"),
    "loss_regularization": ("lam0e+00", "lam1e-02"),
    "adaptive_gating": ("ent0e+00", "ent1e-01"),
    "controlled_fusion": ("dminus0p500", "dplus0p500"),
}
BRANCHES = ("tabular", "image")
METRICS = ("auc", "brier", "ece", "modality_balance", "img_drop_auc", "tab_drop_auc")
FAMILY_SIZE = len(ENDPOINTS) * len(BRANCHES)
CURVES = Path("xai/faithfulness/faithfulness_curves.npz")


def frozen_protocol(art_root, *, expected_dataset):
    protocol = json.loads((art_root / "statest/protocol.json").read_text())
    payload = {k: v for k, v in protocol.items() if k != "protocol_hash"}
    if se._digest(payload) != protocol["protocol_hash"]:
        raise ValueError("Frozen protocol digest mismatch")
    if protocol["dataset"] != expected_dataset or "/".join(art_root.parts[-2:]) != expected_dataset:
        raise ValueError(f"Expected {expected_dataset}, found {protocol['dataset']} under {art_root}. "
                         "Check @@ENV@@ and restart the endpoint analysis.")
    return protocol


def endpoint_inventory(art_root, protocol):
    """Match both validation endpoints to fitted seeds and inventory frozen held-out caches."""
    registry = pd.read_csv(art_root / "summaries/master_results_rows.csv")
    plan = pd.DataFrame(protocol["evaluations"])
    seeds = sorted(protocol["seeds"])
    rows = []
    for strategy, tags in ENDPOINTS.items():
        trained = registry.loc[registry.impl_name.eq(strategy)].copy()
        frozen = plan.loc[plan.strategy.eq(strategy)]
        study_names = {rid.split("/")[0] for rid in frozen.run_id}
        if len(study_names) != 1 or set(trained.run_id.str.split("/").str[0]) != study_names:
            raise ValueError(f"Registry disagrees with frozen study: {strategy}")
        study = study_names.pop()
        trained["auc"] = trained.best_val_auc
        if strategy == "controlled_fusion":
            gamma = pd.read_csv(art_root / "runs" / strategy / study /
                                "controlled_fusion_posthoc_gamma_summary.csv")
            trained = gamma.loc[gamma.delta.isin([-.5, .5])].copy()
            seed_ids = registry.loc[registry.impl_name.eq(strategy)].set_index("seed").run_id
            if (not trained.run_id.eq(trained.seed.map(seed_ids)).all()
                    or not np.allclose(trained.gamma_tab, 1 + trained.delta)
                    or not np.allclose(trained.gamma_img, 1 - trained.delta)):
                raise ValueError("Frozen gamma settings disagree with their canonical checkpoints")
            trained["setting_tag"] = trained.delta.map({-.5: tags[0], .5: tags[1]})
            trained["auc"] = trained.val_auc
        for side, tag in zip(("low", "high"), tags):
            endpoint = trained.loc[trained.setting_tag.eq(tag)].sort_values("seed")
            if endpoint.seed.tolist() != seeds or not np.isfinite(endpoint[list(METRICS)]).all().all():
                raise ValueError(f"Invalid validation endpoint: {strategy}/{tag}")
            for r in endpoint.itertuples():
                test = frozen.loc[frozen.seed.eq(r.seed) & frozen.run_id.eq(r.run_id)]
                if strategy == "controlled_fusion":
                    test = test.loc[test.delta.eq(r.delta)]
                    directory = art_root / "interventions" / strategy / study / f"seed_{r.seed}" / tag
                    ledger = directory / "completed.json"
                    stages = json.loads(ledger.read_text()) if ledger.exists() else {}
                    ready = "permutation" in stages
                    if ready:
                        identity = json.loads((directory / "protocol.json").read_text())
                        if (identity["source_run_id"] != r.run_id or identity["seed"] != r.seed
                                or identity["delta"] != r.delta or
                                se.file_hash(directory / CURVES) != stages["permutation"][str(CURVES)]):
                            raise ValueError(f"Invalid completed gamma intervention: {directory}")
                else:
                    directory = Path(paths.run_dir_abs(r.run_dir, art_root))
                    ready = (directory / CURVES).is_file()
                cached = any((art_root / "statest/predictions" /
                              f"{se._digest(key)}.npz").is_file() for key in test.evaluation_id)
                rows.append(dict(strategy=strategy, endpoint=side, setting=tag, seed=r.seed,
                                 run_id=r.run_id, curves=str(directory / CURVES), xai_ready=ready,
                                 heldout_cached=cached, **{k: getattr(r, k) for k in METRICS}))
    return pd.DataFrame(rows)


def validation_performance(inventory):
    """Published validation AUC per setting; sampling variability here is across fitted seeds."""
    paired = inventory.pivot(index=["strategy", "seed"], columns="endpoint", values=list(METRICS))
    low, high = (paired.xs(side, axis=1, level="endpoint") for side in ("low", "high"))
    differences = (high - low).reset_index()
    for side, frame in (("low", low), ("high", high)):
        differences[f"mb_{side}"] = frame.modality_balance.to_numpy()
        differences[f"tab_drop_{side}"] = frame.tab_drop_auc.to_numpy()
        differences[f"img_drop_{side}"] = frame.img_drop_auc.to_numpy()
        differences[f"drop_sum_{side}"] = (frame.tab_drop_auc + frame.img_drop_auc).to_numpy()
    summaries = []
    for strategy, group in differences.groupby("strategy"):
        for metric in METRICS:
            delta = group[metric]
            omitted = (delta.sum() - delta) / (len(delta) - 1)
            summaries.append(dict(strategy=strategy, metric=metric, difference=delta.mean(),
                                  positive_seeds=int((delta > 0).sum()), n_seeds=len(delta),
                                  seed_sd=delta.std(), omit_seed_min=omitted.min(),
                                  omit_seed_max=omitted.max()))
    return differences, pd.DataFrame(summaries)


def _sample(art_root, protocol):
    for relative in (protocol["validation_snapshot"], "evaluation_frame.parquet"):
        expected = protocol["sources"][str(Path(protocol["art_root"]) / relative)]
        if se.file_hash(art_root / relative) != expected:
            raise ValueError(f"Frozen validation source changed: {relative}")
    validation = json.loads((art_root / protocol["validation_snapshot"]).read_text())
    id_col = validation["row_id_col"]
    frame = pd.read_parquet(art_root / "evaluation_frame.parquet", columns=[id_col, "patient_id", "target"])
    ids = frame[id_col].astype(str).tolist()
    if ids != list(map(str, validation["row_ids"])):
        raise ValueError("Validation identities disagree with the frozen frame")
    gate = next(r for r in protocol["evaluations"] if r["strategy"] == "adaptive_gating")
    study = gate["run_id"].split("/")[0]
    provenance = json.loads((art_root / "runs/adaptive_gating" / study /
                             "adaptive_gating_diagnostics.provenance.json").read_text())
    snapshot = art_root / Path(provenance["subset_snapshot"]).name
    sample = json.loads(snapshot.read_text())
    if verify_snapshot(sample, ids) != provenance["subset_fingerprint"]:
        raise ValueError("XAI sample differs from the canonical study fingerprint")
    frame = frame.iloc[sample["positional_idx"]].copy()
    if (frame[id_col].duplicated().any() or frame.patient_id.isna().any()
            or set(frame.target) != {0, 1} or frame.target.value_counts().nunique() != 1):
        raise ValueError("Expected distinct class-balanced XAI observations with patient IDs")
    return frame, sample


def _curve_gains(path, sample, labels):
    with np.load(path, allow_pickle=False) as data:
        if (not np.array_equal(data["row_id"].astype(str), sample["row_ids"])
                or not np.array_equal(data["val_index"], sample["positional_idx"])
                or not np.array_equal(data["labels"], labels)):
            raise ValueError(f"XAI pairing mismatch: {path}")
        q = data["q_grid"]
        if q[0] != 0 or not np.all(np.diff(q) > 0) or not np.isclose(gain_window(data, .2), .2):
            raise ValueError(f"Invalid primary deletion window: {path}")
        for branch in BRANCHES:
            for arm in ("exp", "rand"):
                curve = data[f"del_{arm}_{branch}"]
                if curve.shape != (len(labels), len(q)) or not np.isfinite(curve).all():
                    raise ValueError(f"Invalid {branch} {arm} curve: {path}")
        areas = [persample_gains(data, branch, "del", q_max=.2) for branch in BRANCHES]
        return np.column_stack(areas) / gain_window(data, .2)


def cluster_intervals(values, labels, patients, n_boot, random_seed):
    """Common patient draws, fixed 1/2 class weights; Bonferroni percentile intervals."""
    _, cluster = np.unique(patients, return_inverse=True)
    n = cluster.max() + 1
    counts = np.zeros((n, 2))
    sums = np.zeros((n, 2, values.shape[1]))
    np.add.at(counts, (cluster, labels), 1)
    np.add.at(sums, (cluster, labels), values)
    if np.any(counts.sum(axis=0) - counts <= 0):
        raise ValueError("Each class requires at least two contributing patients")
    point = (sums.sum(axis=0) / counts.sum(axis=0)[:, None]).mean(axis=0)
    loo = ((sums.sum(axis=0) - sums) / (counts.sum(axis=0) - counts)[:, :, None]).mean(axis=1)
    rng = np.random.default_rng(random_seed)
    draws = np.empty((n_boot, values.shape[1]))
    filled = rejected = 0
    while filled < n_boot:
        m = min(512, n_boot - filled)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=m)
        totals = weights @ counts
        valid = (totals > 0).all(axis=1)
        rejected += int((~valid).sum())
        weighted = np.einsum("bp,pck->bck", weights[valid], sums)
        block = (weighted / totals[valid, :, None]).mean(axis=1)
        draws[filled:filled + len(block)] = block
        filled += len(block)
    tail = .05 / (2 * FAMILY_SIZE)
    lo, hi = np.quantile(draws, (tail, 1 - tail), axis=0)
    return point, lo, hi, loo.min(axis=0), loo.max(axis=0), rejected


def _tradeoff(table):
    if table.ci_lo.isna().any():
        return "incomplete seed grid"
    signs = np.where(table.ci_lo > 0, 1, np.where(table.ci_hi < 0, -1, 0))
    if np.prod(signs) < 0:
        return "tabular gain / image loss" if signs[0] == 1 else "tabular loss / image gain"
    if np.all(signs == 1):
        return "joint gain"
    if np.all(signs == -1):
        return "joint loss"
    for branch, sign in zip(table.index, signs):
        if sign:
            return f"{branch} {'gain' if sign > 0 else 'loss'} only"
    return "unresolved"


def xai_contrasts(art_root, protocol, inventory, n_boot=50_000, random_seed=2026):
    frame, sample = _sample(art_root, protocol)
    labels = frame.target.to_numpy(dtype=int)
    seed_rows, complete, columns = [], [], []
    for strategy, group in inventory.groupby("strategy", sort=False):
        paired = []
        for seed, pair in group.groupby("seed"):
            if not pair.xai_ready.all():
                continue
            files = pair.set_index("endpoint").curves
            diff = _curve_gains(files.high, sample, labels) - _curve_gains(files.low, sample, labels)
            paired.append(diff)
            effect = (diff[labels == 0].mean(axis=0) + diff[labels == 1].mean(axis=0)) / 2
            seed_rows.extend(dict(strategy=strategy, seed=seed, branch=b, difference=x)
                             for b, x in zip(BRANCHES, effect))
        if len(paired) == len(protocol["seeds"]):
            complete.append(np.mean(paired, axis=0))
            columns.extend((strategy, branch) for branch in BRANCHES)
    index = pd.MultiIndex.from_product([ENDPOINTS, BRANCHES], names=["strategy", "branch"])
    table = pd.DataFrame(index=index, columns=["difference", "ci_lo", "ci_hi",
                                               "omit_patient_min", "omit_patient_max"], dtype=float)
    rejected = 0
    if complete:
        *effects, rejected = cluster_intervals(np.column_stack(complete), labels, frame.patient_id,
                                               n_boot, random_seed)
        table.loc[columns, :] = np.column_stack(effects)
    seeds = pd.DataFrame(seed_rows, columns=["strategy", "seed", "branch", "difference"])
    table["paired_seeds"] = seeds.groupby(["strategy", "branch"]).size().reindex(index, fill_value=0)
    for strategy in ENDPOINTS:
        table.loc[strategy, "interpretation"] = _tradeoff(table.loc[strategy])
    metadata = dict(dataset=protocol["dataset"], protocol_hash=protocol["protocol_hash"],
                    sample_fingerprint=sample["fingerprint"], patients=frame.patient_id.nunique(),
                    observations=len(frame), seeds=protocol["seeds"], n_boot=n_boot, random_seed=random_seed,
                    rejected_single_class=rejected, family_size=FAMILY_SIZE,
                    interval="Bonferroni percentile cluster bootstrap, 95% simultaneous nominal coverage; "
                             "0.25% and 99.75% quantiles, equal class and fixed seed weights",
                    scope="Post-hoc internal validation XAI; fitted models fixed; high minus low",
                    xai_metric="Unsigned positive-class Deletion, Q=0.20, window-normalized "
                               "ranked-minus-matched-random logit response; Permutation SHAP / Grad-CAM",
                    omission="Range of estimates with one entire patient omitted and class weights restored",
                    performance="Full-validation run summaries; AUC uses best_val_auc or frozen-gamma val_auc. "
                                "Patient intervals require full-population intact or ablated scores. "
                                "XAI subset probabilities are excluded.",
                    sensitivity="Selected held-out panel: cluster influence-function Wald AUC tests; "
                                "17 AUC and 34 frozen Brier/ECE raw probabilities, Holm over 51.")
    return table.reset_index(), seeds, metadata


def auc_influence(labels, scores):
    """Tie-adjusted placement values for observation-weighted AUC (positive/negative strata)."""
    positive = labels == 1
    n_pos, n_neg = positive.sum(), (~positive).sum()
    if not n_pos or not n_neg:
        raise ValueError("Both classes are required for AUC")
    placement = np.empty(len(scores))
    for mask, sign in ((positive, 1), (~positive, -1)):
        other = np.sort(scores[~mask])
        left = np.searchsorted(other, scores[mask], side="left")
        right = np.searchsorted(other, scores[mask], side="right")
        ranks = (left + right) / (2 * len(other))
        placement[mask] = ranks if sign == 1 else 1 - ranks
    auc = placement[positive].mean()
    return auc, (placement - auc) / np.where(positive, n_pos, n_neg)


def heldout_sensitivity(art_root, protocol):
    """Re-test the 17 selected-panel AUCs, retaining the original 51-hypothesis family."""
    root = art_root / "statest"
    population = json.loads((root / "test_population.json").read_text())
    digest = population.pop("population_hash")
    if (population["protocol_hash"] != protocol["protocol_hash"] or se._digest(population) != digest
            or json.loads((root / "statistics.json").read_text())["protocol_hash"] != protocol["protocol_hash"]):
        raise ValueError("Held-out results and population must match the frozen protocol")
    labels = np.asarray(population["labels"])
    ids = population["image_ids"]
    patients, inverse = np.unique(population["patient_ids"], return_inverse=True)
    if (len(ids) != len(labels) or len(set(ids)) != len(ids) or len(inverse) != len(ids)
            or set(labels) != {0, 1} or len(patients) < 2):
        raise ValueError("Invalid frozen held-out observations")
    plan = pd.DataFrame(protocol["evaluations"]).query("panel == 'selected'")
    metrics, influence = {}, {}
    for strategy, group in plan.groupby("strategy"):
        ordered = group.sort_values("seed")
        if ordered.seed.tolist() != sorted(protocol["seeds"]):
            raise ValueError(f"Incomplete held-out seed pairing: {strategy}")
        scores = []
        for key in ordered.evaluation_id:
            path = root / "predictions" / f"{se._digest(key)}.npz"
            with np.load(path, allow_pickle=False) as data:
                if (str(data["evaluation_id"]) != key or str(data["population_hash"]) != digest
                        or not np.array_equal(data["image_ids"], ids)):
                    raise ValueError(f"Unpaired prediction cache: {path}")
                p = data["probability"]
                se._validate_probability(p, len(ids))
                scores.append(p.astype(float))
        metrics[strategy] = se.metric_values(labels, scores).mean(axis=0)
        terms = [auc_influence(labels, p) for p in scores]
        np.testing.assert_allclose(np.mean([auc for auc, _ in terms]), metrics[strategy][0], atol=1e-12)
        avg = np.mean([term for _, term in terms], axis=0)
        influence[strategy] = np.bincount(inverse, weights=avg, minlength=len(patients))

    table = pd.read_csv(root / "test_contrasts.csv").query("panel == 'selected'").copy()
    strategies = set(ENDPOINTS) | {"vanilla"}
    pairs = [("vanilla", s) for s in ENDPOINTS] + [(c, s) for c in se.CONTROLS for s in strategies]
    expected = {(b, s, m) for b, s in pairs for m in se.METRICS}
    if (len(table) != 51 or set(table[["baseline", "strategy", "metric"]].itertuples(index=False, name=None)) != expected
            or not table.patient_swap_p.between(0, 1).all()):
        raise ValueError("Invalid selected-panel Holm family")
    np.testing.assert_allclose(se._holm(table.patient_swap_p), table.patient_swap_p_holm, atol=1e-12)
    table["sensitivity_p"] = table.patient_swap_p
    table["method"] = "frozen patient-block swap"
    for r in table.itertuples():
        delta = (metrics[r.strategy] - metrics[r.baseline])[se.METRICS.index(r.metric)]
        np.testing.assert_allclose(delta, r.difference, rtol=0, atol=1e-10)
        if r.metric != "auc":
            continue
        contributions = influence[r.strategy] - influence[r.baseline]
        stderr = np.sqrt(len(patients) / (len(patients) - 1) * (contributions @ contributions))
        if stderr == 0:
            table.loc[r.Index, ["sensitivity_p", "method"]] = [
                1.0 if delta == 0 else np.nan, "degenerate cluster variance"]
            continue
        p = 2 * norm.sf(abs(delta) / stderr)
        table.loc[r.Index, ["cluster_se", "wald_ci_lo", "wald_ci_hi", "sensitivity_p", "method"]] = [
            stderr, delta - norm.ppf(.975) * stderr, delta + norm.ppf(.975) * stderr, p,
            "paired cluster sandwich Wald"]
    table["sensitivity_p_holm"] = se._holm(table.sensitivity_p.fillna(1))
    table.loc[table.sensitivity_p.isna(), "sensitivity_p_holm"] = np.nan
    return table


def save_posthoc(art_root, metadata, tables):
    """Atomically publish related CSVs and methods as a separate, replaceable analysis."""
    protocol = frozen_protocol(art_root, expected_dataset=metadata["dataset"])
    if metadata["protocol_hash"] != protocol["protocol_hash"]:
        raise ValueError("Endpoint results do not match the destination protocol")
    required = {"endpoint_inventory", "validation_performance", "validation_performance_by_seed",
                "validation_xai", "validation_xai_by_seed", "heldout_sensitivity"}
    if protocol["dataset"] == "isic24/enhanced":
        required.add("validation_auc_variance")
        if not metadata.get("auc_variance"):
            raise ValueError("Run @@ENDPOINT_AUC_VARIANCE@@ before exporting ISIC24")
    if set(tables) != required:
        raise ValueError(f"Unexpected or missing endpoint tables: {sorted(required ^ set(tables))}")
    xai = tables["validation_xai"]
    if len(xai) != FAMILY_SIZE or not xai.paired_seeds.eq(len(protocol["seeds"])).all():
        raise ValueError("Incomplete paired XAI results. Check @@ENDPOINT_COVERAGE@@.")
    destination = art_root / "statest/endpoint_posthoc.zip"
    with NamedTemporaryFile(dir=destination.parent, suffix=".zip", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("methods.json", json.dumps(metadata, indent=2, allow_nan=False))
            for name, table in tables.items():
                archive.writestr(f"{name}.csv", table.to_csv(index=False))
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination
