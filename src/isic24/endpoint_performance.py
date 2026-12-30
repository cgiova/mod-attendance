"""Post-hoc patient-paired performance at the two bimodal endpoints of each strategy."""

import gc
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import endpoint_statistics as ep, paths, statistical_evaluation as se


def _resample(y, patient, low, high, weights, signs, *, validation):
    """Evaluate every draw from patient totals and positive-negative pair counts."""
    n = weights.shape[1]
    pos, neg = y == 1, y == 0
    ip, p = np.unique(patient[pos], return_inverse=True)
    jn, q = np.unique(patient[neg], return_inverse=True)
    pairs = p[:, None] * len(jn) + q
    sizes = np.bincount(patient, minlength=n)
    totals = weights @ sizes
    positives = weights @ np.bincount(patient[pos], minlength=n)

    def ranks(scores):
        # Keras AUC uses 200 thresholds on validation. The test panel uses exact ranks.
        return np.maximum(1, np.ceil(scores.astype('float32') * 199)) if validation else scores

    def concordance(a, b):
        return np.sign(a[pos, None] - b[None, neg]) * 0.5

    def residuals(scores):
        bins = np.minimum((scores * 15).astype(int), 14)
        out = np.zeros((n, len(scores), 15))
        np.add.at(out, (patient, np.arange(len(scores))[:, None], bins), scores - y)
        return out.reshape(n, -1)

    a, b = ranks(low), ranks(high)
    delta = np.zeros(pairs.shape)
    cross = np.zeros_like(delta)
    for left, right in zip(a, b):
        delta += concordance(right, right) - concordance(left, left)
        cross += concordance(right, left) - concordance(left, right)
    delta /= len(a)
    cross /= len(a)
    kernel = np.bincount(pairs.ravel(), weights=delta.ravel(),
                         minlength=len(ip) * len(jn)).reshape(len(ip), len(jn))
    boot_auc = ((weights[:, ip] @ kernel) * weights[:, jn]).sum(axis=1) / (
        positives * (totals - positives))
    # Swapping both observations reverses a pair's difference, so it is linear in their signs.
    swap_terms = np.bincount(patient[pos], weights=(delta + cross).sum(axis=1), minlength=n)
    swap_terms += np.bincount(patient[neg], weights=(delta - cross).sum(axis=0), minlength=n)
    swap_auc = signs @ swap_terms / (2 * delta.size)
    losses = np.bincount(patient, weights=((high-y)**2 - (low-y)**2).mean(axis=0))
    ra, rb = residuals(low), residuals(high)
    boot_ece = (np.abs(weights @ rb) - np.abs(weights @ ra)).sum(axis=1) / (len(a) * totals)
    center, offset = (rb + ra).sum(axis=0), signs @ (rb - ra)
    swap_ece = (np.abs(center + offset) - np.abs(center - offset)).sum(axis=1) / (2 * len(a) * len(y))
    boot = np.column_stack((boot_auc, weights @ losses / totals, boot_ece))
    swaps = np.column_stack((swap_auc, signs @ losses / len(y), swap_ece))
    point = []
    for scores, ranked in ((low, a), (high, b)):
        values = se.metric_values(y, scores)
        if validation:
            values[:, 0] = se.metric_values(y, ranked / 199.)[:, 0]
        point.append(values)
    return point, boot, swaps


def analyze(frame, plan, scores, protocol, split):
    """Shared patient draws across all seeds, endpoints and strategies within one split."""
    y = frame.target.to_numpy(dtype=int)
    patients, patient = np.unique(frame.patient_id.astype(str), return_inverse=True)
    n = len(patients)
    if set(y) != {0, 1} or frame.patient_id.isna().any() or split not in ('validation', 'test'):
        raise ValueError("Expected validation or test rows with patient IDs and both classes")
    rng = np.random.default_rng(protocol['random_seed'])
    weights = rng.multinomial(n, np.full(n, 1 / n), size=protocol['n_boot'])
    counts = np.stack([np.bincount(patient[y == k], minlength=n) for k in (0, 1)])
    rejected = 0
    while (invalid := (weights @ counts.T == 0).any(axis=1)).any():
        rejected += int(invalid.sum())
        weights[invalid] = rng.multinomial(n, np.full(n, 1 / n), size=invalid.sum())
    weights = weights.astype(float)
    signs = 1. - 2 * rng.integers(2, size=(protocol['n_permutations'], n))
    contrasts, per_seed = [], []
    seeds = sorted(protocol['seeds'])
    for strategy, settings in ep.ENDPOINTS.items():
        arrays = []
        for side, setting in zip(('low', 'high'), settings):
            rows = plan[(plan.strategy == strategy) & (plan.endpoint == side)].sort_values('seed')
            if rows.seed.tolist() != seeds or not rows.setting.eq(setting).all():
                raise ValueError(f"Incomplete or mismatched endpoint: {strategy}/{side}")
            arrays.append(np.stack([scores[key] for key in rows.evaluation_id]).astype(float))
        with threadpool_limits(limits=4, user_api="blas"):
            (lo, hi), boot, swaps = _resample(y, patient, *arrays, weights, signs,
                                             validation=split == 'validation')
        diff = hi - lo
        observed = diff.mean(axis=0)
        ci = np.quantile(boot, [.025, .975], axis=0)
        exceed = (np.abs(swaps) >= np.abs(observed) - 1e-12).sum(axis=0)
        for j, metric in enumerate(se.METRICS):
            for i, seed in enumerate(seeds):
                per_seed.append(dict(strategy=strategy, metric=metric, seed=seed,
                                     low=lo[i, j], high=hi[i, j], difference=diff[i, j]))
            contrasts.append(dict(strategy=strategy, metric=metric, low_setting=settings[0],
                                  high_setting=settings[1], low=lo[:, j].mean(), high=hi[:, j].mean(),
                                  difference=observed[j], ci_lo=ci[0, j], ci_hi=ci[1, j],
                                  favorable_seeds=int(((diff[:, j] if j == 0 else -diff[:, j]) > 1e-12).sum()),
                                  patient_swap_p=(1 + exceed[j]) / (1 + len(swaps))))
    table = pd.DataFrame(contrasts)
    table['patient_swap_p_holm'] = se._holm(table.patient_swap_p)
    methods = dict(dataset=protocol['dataset'], protocol_hash=protocol['protocol_hash'],
                   split=split, patients=n, observations=len(y), seeds=seeds,
                   scope="Post-hoc high minus low, observation-weighted metrics averaged over fitted seeds",
                   auc="Keras AUC (200 thresholds)" if split == 'validation' else "Exact rank AUC",
                   ece=protocol['ece'], n_boot=len(weights), rejected_single_class=rejected,
                   interval="Pointwise 95% paired patient-cluster percentile bootstrap, fitted models fixed",
                   n_permutations=len(signs), random_seed=protocol['random_seed'],
                   test="Two-sided patient-block prediction swap across all seeds, plus-one correction",
                   multiplicity="Holm across five strategies and three metrics per dataset and split")
    return table, pd.DataFrame(per_seed), methods


def prediction_plan(root, protocol):
    """Bind the endpoint pairs to the original run configs, including neutral fusion fits."""
    inventory = ep.endpoint_inventory(root, protocol)
    registry = pd.read_csv(root / 'summaries/master_results_rows.csv').set_index('run_id')
    records, hashes = [], {}
    for r in inventory.itertuples():
        directory = Path(paths.run_dir_abs(registry.at[r.run_id, 'run_dir'], root))
        config = directory / 'config.json'
        if se.file_hash(config) != protocol['sources'][str(config)]:
            raise ValueError(f"Changed endpoint config: {config}")
        cfg = json.loads(config.read_text())
        fusion = r.strategy == 'controlled_fusion'
        tag = 'base' if fusion else r.setting
        if (cfg['run_id'], cfg['impl_name'], cfg['setting_tag'], cfg['seed'], cfg['dataset']) != (
                r.run_id, r.strategy, tag, r.seed, protocol['dataset']):
            raise ValueError(f"Unpaired endpoint config: {config}")
        checkpoint = directory / 'checkpoints' / f"best_{cfg['model_name']}.keras"
        if checkpoint not in hashes:
            digest = se.file_hash(checkpoint)
            if digest != protocol['sources'].get(str(checkpoint), digest):
                raise ValueError(f"Changed frozen checkpoint: {checkpoint}")
            hashes[checkpoint] = digest
        delta = (-.5 if r.endpoint == 'low' else .5) if fusion else 0.
        key = f"{r.strategy}:{tag}:d{delta:+.3f}:s{r.seed}"
        records.append(dict(strategy=r.strategy, setting=r.setting, endpoint=r.endpoint, seed=r.seed,
                            run_id=r.run_id, delta=delta, evaluation_id=key, checkpoint=str(checkpoint),
                            checkpoint_hash=hashes[checkpoint], heldout_cached=r.heldout_cached,
                            val_auc=r.auc, val_brier=r.brier, val_ece=r.ece))
    return pd.DataFrame(records)


def _population(root, protocol, split, fs):
    validation = pd.read_parquet(root / 'evaluation_frame.parquet')
    snapshot = json.loads((root / protocol['validation_snapshot']).read_text())
    ids = validation[snapshot['row_id_col']].astype(str)
    if ids.tolist() != list(map(str, snapshot['row_ids'])) or not ids.is_unique:
        raise ValueError("Frozen validation row mismatch")
    dataset, variant = protocol['dataset'].split('/')
    if split == 'validation':
        image = paths.data_dir(dataset) / 'train-image.hdf5'
        population_hash = se._digest([protocol['protocol_hash'], split, se.file_hash(image)])
        return validation.assign(image_id=ids), image, population_hash
    if split != 'test':
        raise ValueError("Expected validation or test")
    population = json.loads((root / 'statest/test_population.json').read_text())
    digest = population.pop('population_hash')
    if population['protocol_hash'] != protocol['protocol_hash'] or se._digest(population) != digest:
        raise ValueError("Frozen test population mismatch")
    data = paths.data_path(dataset, variant)
    image = paths.data_dir(dataset) / 'test-image.hdf5'
    pattern = 'enhanced_{}_metadata_clean.parquet' if dataset == 'isic24' else '{}-metadata.parquet'
    test, source = (data / pattern.format(s) for s in ('test', 'train'))
    for path in (test, source, image):
        if se.file_hash(path) != population['files'][str(path)]:
            raise ValueError(f"Changed test input: {path}")
    frame, medians = se.prepare_test_frame(
        pd.read_parquet(test), pd.read_parquet(source), pd.read_parquet(root / 'training_frame.parquet'),
        validation, snapshot, dataset=protocol['dataset'], features={k: v.dtype for k, v in fs.features.items()})
    if (frame.image_id.tolist() != population['image_ids'] or frame.target.tolist() != population['labels']
            or frame.patient_id.astype(str).tolist() != population['patient_ids']
            or medians != population['training_feature_medians']):
        raise ValueError("Test preprocessing disagrees with frozen population")
    return frame, image, digest


def _load_scores(path, key, population_hash, ids, checkpoint_hash):
    with np.load(path, allow_pickle=False) as saved:
        if (str(saved['evaluation_id']) != key or str(saved['population_hash']) != population_hash
                or not np.array_equal(saved['image_ids'], ids)
                or (checkpoint_hash and str(saved['checkpoint_hash']) != checkpoint_hash)):
            raise ValueError(f"Endpoint prediction identity mismatch: {path}")
        scores = saved['probability']
    se._validate_probability(scores, len(ids))
    return scores


def _predict(root, protocol, plan, split, frame, image, fs, population_hash):
    import keras
    import keras_cv  # Register serialized backbones.
    import tensorflow as tf
    from . import mod_attendance  # Register serialized fusion layers.
    from .xai_driver import assert_fs_matches_model

    cache = root / 'statest/endpoint_predictions' / split
    cache.mkdir(parents=True, exist_ok=True)
    ids = frame.image_id.to_numpy(dtype=str)
    scores, pending = {}, []
    for r in plan.itertuples():
        frozen = split == 'test' and r.heldout_cached
        folder = root / 'statest/predictions' if frozen else cache
        target = folder / f"{se._digest(r.evaluation_id)}.npz"
        if target.exists():
            scores[r.evaluation_id] = _load_scores(target, r.evaluation_id, population_hash,
                                                   ids, None if frozen else r.checkpoint_hash)
        else:
            pending.append((r, target))
    print(f"[{split}] {len(scores)} cached, {len(pending)} to predict on {len(ids)} observations")
    dataset, current = None, None
    start = monotonic()
    for i, (r, target) in enumerate(pending, 1):
        # A fixed scale is part of the graph. Reuse weights only within a single setting.
        if current != r.setting:
            if current is not None:
                del predict, model
                keras.backend.clear_session()
                gc.collect()
            model = keras.models.load_model(r.checkpoint, compile=False, safe_mode=False)
            assert_fs_matches_model(model, fs, r.run_id)
            shape = next(tuple(t.shape[1:]) for t in model.inputs if len(t.shape) == 4)
            if dataset is None:
                dataset = se._test_dataset(frame, fs, image, shape, protocol['batch_size'])
            predict = tf.function(lambda x: model(x, training=False), input_signature=[dataset.element_spec])
            current = r.setting
        else:
            model.load_weights(r.checkpoint)
        if r.strategy == 'controlled_fusion':
            fusion = model.get_layer('fusion_with_gamma')
            fusion.gamma_img.assign(1 - r.delta)
            fusion.gamma_tab.assign(1 + r.delta)
        prob = np.concatenate([np.asarray(predict(x)).reshape(-1) for x in dataset])
        se._validate_probability(prob, len(frame))
        with NamedTemporaryFile(dir=cache, delete=False) as stream:
            np.savez_compressed(stream, probability=prob, image_ids=ids, population_hash=population_hash,
                                checkpoint_hash=r.checkpoint_hash, evaluation_id=r.evaluation_id)
        Path(stream.name).replace(target)
        scores[r.evaluation_id] = prob
        eta = (monotonic() - start) * (len(pending) - i) / i
        print(f"[{split}] {i}/{len(pending)} {r.evaluation_id}  ETA {eta/60:.1f} min", flush=True)
    return scores


def run(dataset, split):
    """Resume one cohort and export an independent analysis without changing the frozen test."""
    import keras
    from .xai_driver import feature_space_fingerprint

    root = paths.art_path(*dataset.split('/'))
    protocol = ep.frozen_protocol(root, expected_dataset=dataset)
    for name in ('evaluation_frame.parquet', 'training_frame.parquet',
                 protocol['validation_snapshot'], protocol['feature_space_file']):
        if se.file_hash(root / name) != protocol['sources'][str(root / name)]:
            raise ValueError(f"Changed frozen source: {name}")
    fs = keras.models.load_model(root / protocol['feature_space_file'])
    if feature_space_fingerprint(fs)[1] != protocol['feature_space_fingerprint']:
        raise ValueError("FeatureSpace fingerprint mismatch")
    frame, image, population_hash = _population(root, protocol, split, fs)
    plan = prediction_plan(root, protocol)
    scores = _predict(root, protocol, plan, split, frame, image, fs, population_hash)
    table, per_seed, methods = analyze(frame, plan, scores, protocol, split)
    methods['population_hash'] = population_hash
    if split == 'validation':
        for side in ('low', 'high'):
            saved = plan[plan.endpoint == side].set_index(['strategy', 'seed'])
            values = per_seed.pivot(index=['strategy', 'seed'], columns='metric', values=side)
            errors = {k: (values[k] - saved['val_' + k]).abs().max() for k in se.METRICS}
            methods[side + '_max_abs_replay_error'] = errors
            print(f"[validation] {side} maximum absolute difference from registry: {errors}")
    destination = root / 'statest' / f'endpoint_performance_{split}.zip'
    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        with ZipFile(stream, 'w', compression=ZIP_DEFLATED) as archive:
            archive.writestr('methods.json', json.dumps(methods, indent=2, allow_nan=False))
            for name, data in [('contrasts', table), ('per_seed', per_seed), ('plan', plan)]:
                archive.writestr(name + '.csv', data.to_csv(index=False))
    Path(stream.name).replace(destination)
    print(f"[{split}] {len(table)} comparisons saved to {destination}")
    return table
