"""Numerical checks; --frozen also exercises the four notebook entry points in memory."""
import io
import json
import sys
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from isic24 import endpoint_statistics as ep
from isic24 import endpoint_performance as perf


def test_patient_endpoint_performance():
    import keras
    y = np.array([0, 0, 1, 0, 1, 1, 1, 0])
    patients = np.array([0, 1, 1, 1, 2, 3, 3, 4])
    rng = np.random.default_rng(42)
    low, high = rng.random((2, 6, len(y)))
    low[:, :4] = [0, .5, .5, 1]
    high[:, :4] = [1, .501, .5, 0]
    weights = rng.multinomial(5, np.full(5, .2), size=20)
    weights = np.array([w for w in weights if len(set(y[w[patients] > 0])) == 2], dtype=float)
    signs = 1. - 2 * rng.integers(2, size=(20, 5))
    for validation in [False, True]:
        def direct(probs, w=None):
            values = ep.se.metric_values(y, probs, w)
            if validation:
                bins = np.maximum(1, np.ceil(probs.astype('float32') * 199))
                values[:, 0] = ep.se.metric_values(y, bins / 199., w)[:, 0]
            return values

        (a, b), boot, swaps = perf._resample(y, patients, low, high, weights, signs,
                                            validation=validation)
        if validation:
            for prob, metrics in zip(high, b):
                auc = keras.metrics.AUC()
                auc.update_state(y, prob)
                np.testing.assert_allclose(metrics[0], float(auc.result()), atol=1e-6)
        for w, row in zip(weights[:, patients], boot):
            np.testing.assert_allclose(row, (direct(high, w)-direct(low, w)).mean(axis=0), atol=1e-12)
        for mask, row in zip(signs[:, patients] < 0, swaps):
            left, right = np.where(mask, high, low), np.where(mask, low, high)
            np.testing.assert_allclose(row, (direct(right)-direct(left)).mean(axis=0), atol=1e-12)

    frame = pd.DataFrame(dict(target=y, patient_id=patients))
    plan, scores = [], {}
    for strategy, settings in ep.ENDPOINTS.items():
        for side, setting, probs in zip(('low', 'high'), settings, (low, high)):
            for seed, prob in enumerate(probs):
                key = (strategy, side, seed)
                scores[key] = prob
                plan.append(dict(strategy=strategy, endpoint=side, setting=setting,
                                 seed=seed, evaluation_id=key))
    plan = pd.DataFrame(plan).sample(frac=1, random_state=4)
    protocol = dict(seeds=list(range(6)), dataset='example', protocol_hash='hash',
                    ece='15 bins', n_boot=100, n_permutations=500, random_seed=2026)
    contrasts, seed_table, methods = perf.analyze(frame, plan, scores, protocol, 'test')
    assert len(contrasts) == 15 and len(seed_table) == 90 and methods['patients'] == 5
    np.testing.assert_allclose(contrasts.difference, np.tile(
        (ep.se.metric_values(y, high) - ep.se.metric_values(y, low)).mean(axis=0), 5))
    np.testing.assert_allclose(contrasts.patient_swap_p_holm, ep.se._holm(contrasts.patient_swap_p))
    with np.testing.assert_raises_regex(ValueError, 'Incomplete'):
        perf.analyze(frame, plan.iloc[1:], scores, protocol, 'test')


def test_cluster_bootstrap():
    patients = np.array([0, 0, 1, 1, 1, 2, 3])
    labels = np.array([0, 1, 0, 0, 1, 1, 1])
    values = np.column_stack((np.arange(7), [3, 5, 1, 8, 2, 9, 0]))
    rng = np.random.default_rng(38)
    draws = []
    rejected = 0

    def mean(rows):
        return np.mean([values[rows][labels[rows] == c].mean(axis=0) for c in (0, 1)], axis=0)

    while len(draws) < 400:
        for weights in rng.multinomial(4, [.25] * 4, size=400 - len(draws)):
            rows = np.repeat(np.arange(len(labels)), weights[patients])
            if len(set(labels[rows])) == 2:
                draws.append(mean(rows))
            else:
                rejected += 1
    omitted = [mean(np.flatnonzero(patients != p)) for p in set(patients)]
    point, lo, hi, low_loo, high_loo, invalid = ep.cluster_intervals(values, labels, patients, 400, 38)
    np.testing.assert_allclose(point, mean(np.arange(len(labels))))
    np.testing.assert_allclose([lo, hi], np.quantile(draws, [.0025, .9975], axis=0))
    np.testing.assert_allclose([low_loo, high_loo], [np.min(omitted, axis=0), np.max(omitted, axis=0)])
    assert invalid == rejected > 0


def test_paired_auc_covariance():
    y = np.array([0, 1, 0, 0, 1, 0, 1])
    patients = np.array([0, 0, 1, 2, 3, 2, 3])
    a = np.array([[.2, .4, .6, .3, .3, .1, .6], [.3, .7, .1, .2, .1, .3, .8]])
    b = 1 - a[:, ::-1]

    def direct(weights):
        def auc(p):
            differences = p[y == 1, None] - p[y == 0]
            w = weights[y == 1, None] * weights[y == 0]
            return np.average((differences > 0) + .5 * (differences == 0), weights=w)
        return np.mean([auc(pb) - auc(pa) for pa, pb in zip(a, b)])

    point, terms = [], []
    for pa, pb in zip(a, b):
        va, ia = ep.auc_influence(y, pa)
        vb, ib = ep.auc_influence(y, pb)
        point.append(vb - va)
        terms.append(ib - ia)
    np.testing.assert_allclose(np.mean(point), direct(np.ones(len(y))), atol=1e-14)
    contributions = np.bincount(patients, weights=np.mean(terms, axis=0))
    for p, influence in enumerate(contributions):
        step = 1e-5 * (patients == p)
        derivative = (direct(1 + step) - direct(1 - step)) / 2e-5
        np.testing.assert_allclose(influence, derivative, atol=1e-10)


def test_archive():
    root = Path("/virtual/isic24/enhanced")
    protocol = dict(dataset="isic24/enhanced", seeds=[8, 47, 53, 71, 90, 101])
    protocol["protocol_hash"] = ep.se._digest(protocol)
    meta = dict(protocol, auc_variance="paired test")
    tables = {name: pd.DataFrame({"n": [6]}) for name in (
        "endpoint_inventory", "validation_performance", "validation_performance_by_seed",
        "validation_xai_by_seed", "heldout_sensitivity", "validation_auc_variance")}
    tables["validation_xai"] = pd.DataFrame({"paired_seeds": [6] * ep.FAMILY_SIZE})
    buffer = io.BytesIO()
    with patch.object(Path, "read_text", return_value=json.dumps(protocol)), \
            patch.object(ep, "NamedTemporaryFile") as temporary, \
            patch.object(ep, "ZipFile", side_effect=lambda _, *a, **kw: ZipFile(buffer, *a, **kw)), \
            patch.object(Path, "replace") as replace, patch.object(Path, "unlink"):
        with np.testing.assert_raises_regex(ValueError, "Expected brset/plain"):
            ep.frozen_protocol(root, expected_dataset="brset/plain")
        with np.testing.assert_raises_regex(ValueError, "destination protocol"):
            ep.save_posthoc(root, dict(meta, protocol_hash="stale"), tables)
        with np.testing.assert_raises_regex(ValueError, "ENDPOINT_AUC_VARIANCE"):
            ep.save_posthoc(root, protocol, tables)
        with np.testing.assert_raises_regex(ValueError, "validation_auc_variance"):
            ep.save_posthoc(root, meta, {k: v for k, v in tables.items() if k != "validation_auc_variance"})
        with np.testing.assert_raises_regex(ValueError, "Incomplete paired"):
            ep.save_posthoc(root, meta, dict(tables, validation_xai=tables["validation_xai"].iloc[:-1]))
        temporary.assert_not_called()
        temporary.return_value.__enter__.return_value.name = "/virtual/tmp.zip"
        path = ep.save_posthoc(root, meta, tables)
        assert path == root / "statest/endpoint_posthoc.zip"
        replace.assert_called_once_with(path)
    with ZipFile(buffer) as archive:
        assert json.loads(archive.read("methods.json")) == meta
        assert pd.read_csv(archive.open("validation_auc_variance.csv")).n.tolist() == [6]


def test_frozen():
    for dataset, variant, patients, fixed in [
        ("isic24", "enhanced", 76, [.3465, -.3616]), ("brset", "plain", 57, [.0283, .2092]),
        ("symile", "processed", 147, None), ("cmmd", "processed", 220, None),
    ]:
        root = ROOT / "artifacts" / dataset / variant
        namespace = dict(print=lambda *args: None)
        notebook = ROOT / "notebooks/modality_attendance" / dataset / f"{dataset}_modattendance_statest.ipynb"
        for cell in json.loads(notebook.read_text())["cells"]:
            code = "".join(cell["source"])
            if code.startswith("# @@ENV@@"):
                exec(compile(code, str(notebook), "exec"), namespace)
                assert namespace["ART_PATH"] == root
                namespace["display"] = lambda *args: None
            elif code.startswith(("# @@ENDPOINT_COVERAGE@@", "# @@ENDPOINT_CONTRASTS@@",
                                  "# @@HELDOUT_AUC_SENSITIVITY@@", "# @@ENDPOINT_AUC_VARIANCE@@")):
                exec(compile(code, str(notebook), "exec"), namespace)
            elif code.startswith("# @@POSTHOC_EXPORT@@"):
                with patch.object(ep, "save_posthoc") as save:
                    exec(compile(code, str(notebook), "exec"), namespace)
                destination, methods, tables = save.call_args.args
                assert destination == root and methods["dataset"] == f"{dataset}/{variant}"
                assert ("validation_auc_variance" in tables) == ("auc_variance" in methods) == (dataset == "isic24")
        table = namespace["xai"]
        meta = namespace["endpoint_methods"]
        assert meta["patients"] == patients and len(table) == meta["family_size"] == 10
        assert table.paired_seeds.eq(6).all()
        assert np.isfinite(table[["difference", "ci_lo", "ci_hi"]]).all().all()
        if fixed is not None:
            rows = table.query("strategy == 'fixed_scaling'").set_index("branch").loc[list(ep.BRANCHES)]
            np.testing.assert_allclose(rows.difference, fixed, rtol=0, atol=.00005)
            for column in ("omit_patient_min", "omit_patient_max"):
                np.testing.assert_array_equal(np.sign(rows[column]), np.sign(fixed))
        inventory = namespace["endpoint_inventory"]
        assert not inventory.groupby(["strategy", "seed"]).heldout_cached.all().any()
        assert len(namespace["performance_by_seed"]) == 30
        sensitivity = namespace["auc_sensitivity"]
        assert len(sensitivity) == 51 and sensitivity.sensitivity_p.notna().all()
        other = sensitivity.query("metric != 'auc'")
        np.testing.assert_array_equal(other.sensitivity_p, other.patient_swap_p)
        raw = sensitivity.sensitivity_p.to_numpy()
        closed = [max(t * (raw >= t).sum() for t in raw if t <= p) for p in raw]
        np.testing.assert_allclose(sensitivity.sensitivity_p_holm, np.minimum(1, closed))
        if dataset == "isic24":
            variance = namespace["auc_variance"].set_index("strategy")
            assert set(variance.index) == set(ep.ENDPOINTS) and (variance.n_seeds == 6).all()
            for strategy, group in inventory.groupby("strategy"):
                paired = group.pivot(index="seed", columns="endpoint", values="auc")
                covariance = paired.cov()
                low_var, high_var = covariance.loc["low", "low"], covariance.loc["high", "high"]
                cross = covariance.loc["low", "high"]
                r = (high_var - low_var) / np.sqrt((high_var + low_var)**2 - (2 * cross)**2)
                expected_p = 2 * t.sf(abs(r) * np.sqrt(4 / (1 - r**2)), 4)
                np.testing.assert_allclose(variance.loc[strategy, ["variance_low", "variance_high", "p"]],
                                           [low_var, high_var, expected_p])
        print(f"PASS {dataset}: endpoint and held-out notebook cells")


if __name__ == "__main__":
    test_patient_endpoint_performance()
    print("PASS validation and held-out endpoint patient bootstrap, swaps and Holm")
    test_cluster_bootstrap()
    test_paired_auc_covariance()
    test_archive()
    print("PASS patient resampling, paired AUC influence and separate export")
    if "--frozen" in sys.argv:
        test_frozen()
