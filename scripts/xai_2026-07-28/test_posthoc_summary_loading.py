"""Check notebook prediction and faithfulness summaries in memory."""
import io
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from isic24 import xai_subset as xs


def test_posthoc_summary_loading():
    for dataset in ("brset", "cmmd", "isic24", "symile"):
        check_summary_loading(ROOT / f"notebooks/modality_attendance/{dataset}/{dataset}_modattendance_posthoc.ipynb")


def check_summary_loading(notebook):
    cells = ["".join(cell["source"]) for cell in json.loads(notebook.read_text())["cells"]]
    parameters = next(source for source in cells if source.startswith("# @@PARAMETERS@@"))
    start = parameters.index("cf_combined =")
    loading = parameters[start:parameters.index("\nprint(", start)]
    gate = next(source for source in cells if source.startswith("# @@GATE_DIAGNOSTICS@@"))
    guard = gate[gate.index("_TRAINED ="):gate.index("all_diag =")]

    seeds = [8, 47, 53, 71, 90, 101]
    settings = [("ent0e+00", 0.0), ("base", 1e-4), ("ent1e-03", 1e-3),
                ("ent1e-02", 1e-2), ("ent1e-01", 1e-1)]
    clean = pd.DataFrame([
        dict(run_id=f"study/seed_{seed}__{tag}__e20",
             run_dir=f"/data with spaces/runs/study/seed_{seed}/{tag}__e20",
             setting_tag=tag, seed=seed, entropy_weight=weight, base_auc=.9,
             img_drop_auc=.1, tab_drop_auc=.05, brier=.1, ece=.02,
             model_name=f"adaptive_gating__{tag}")
        for tag, weight in settings for seed in seeds
    ])
    clean_csv = clean.to_csv(index=False)
    padded_csv = "\n".join(
        ",".join(f"  {value}  " for value in line.split(","))
        for line in clean_csv.splitlines()
    )
    read_csv = pd.read_csv
    for cf_csv, ag_csv in ((clean_csv, padded_csv), (padded_csv, clean_csv)):
        summaries = {
            os.path.join("cf", "combined_summary.csv"): cf_csv,
            os.path.join("ag", "combined_summary.csv"): ag_csv,
        }
        namespace = dict(pd=pd, os=os, cf_study_dir="cf", ag_study_dir="ag",
                         TRAINING_SEEDS=seeds, EXPECTED_SETTINGS={"adaptive_gating": 5})
        with patch.object(pd, "read_csv", side_effect=lambda path: read_csv(io.StringIO(summaries[path]))):
            exec(compile(loading, str(notebook), "exec"), namespace)
        for name in ("cf_combined", "ag_combined"):
            pd.testing.assert_frame_equal(namespace[name], clean)
        exec(compile(guard, str(notebook), "exec"), namespace)


def test_master_table_exports_saved_faithfulness():
    art_root = Path("/local/artifacts")
    registry = pd.DataFrame({
        "run_id": ["run-8", "run-47"],
        "run_dir": ["/training/runs/seed_8", "/training/runs/seed_47"],
        "impl_name": ["adaptive_gating"] * 2,
        "setting_tag": ["ent1e-01"] * 2,
        "best_val_auc": [0.8, 0.9],
    })
    combined = pd.DataFrame({
        "run_id": ["run-47", "run-8"],
        "run_dir": ["/xai/runs/archived_seed_47", "/xai/runs/archived_seed_8"],
        "faithfulness_gain": [0.36, 0.24],
        "faithfulness_image_ins_gain": [0.18, 0.06],
        "grad_faithfulness_joint_del_gain": [0.48, 0.36],
    })
    strata = pd.DataFrame([
        ("run-47", "canonical", "abs", "image", "ins", .2, .2, "all", .10),
        ("run-8", "canonical", "abs", "image", "ins", .2, .2, "all", .04),
        ("run-8", "canonical", "abs", "image", "ins", .2, .2, "class_pos", .12),
        ("run-47", "canonical", "abs", "image", "ins", .6, .6, "all", .18),
        ("run-8", "canonical", "abs", "image", "ins", .6, .6, "all", .06),
    ], columns=["run_id", "source", "mode", "method", "direction", "q_max", "q_width",
                "stratum", "gain_all_n"])
    inputs = {"combined_faithfulness.csv": combined, "faithfulness_strata.csv": strata}

    for notebook in sorted((ROOT / "notebooks/modality_attendance").glob("*/*posthoc.ipynb")):
        cells = json.loads(notebook.read_text())["cells"]
        source = next("".join(c["source"]) for c in cells if c.get("source")
                      and c["source"][0].startswith("# @@MASTER_TABLE@@"))
        ns = dict(xs=xs, os=os, ART_PATH=art_root, SUMMARIES_PATH=art_root / "summaries",
                  CANONICAL={}, N_CANONICAL_RUNS=2, display=lambda frame: None)
        with patch.object(xs, "build_registry", return_value=registry.copy()), \
                patch.object(Path, "exists", return_value=True), \
                patch.object(pd, "read_csv", side_effect=lambda path: inputs[path.name]), \
                patch.object(os, "makedirs"), patch.object(xs, "stamp_aggregate"), \
                patch.object(pd.DataFrame, "to_csv", autospec=True) as write:
            exec(compile(source, str(notebook), "exec"), ns)
        master, summary = [call.args[0] for call in write.call_args_list]
        assert master.faithfulness_image_ins_gain.tolist() == [0.06, 0.18]
        normalized = "faithfulness_canonical_abs_image_ins_gain_q0p2_norm"
        assert summary[("faithfulness_image_ins_gain", "mean")].iloc[0] == 0.12
        assert summary[("grad_faithfulness_joint_del_gain", "count")].iloc[0] == 2
        assert abs(summary[(normalized, "mean")].iloc[0] - 0.35) < 1e-12
        assert summary[(normalized.replace("0p2", "0p6"), "mean")].iloc[0] == 0.2


if __name__ == "__main__":
    test_posthoc_summary_loading()
    test_master_table_exports_saved_faithfulness()
    print("PASS: prediction and faithfulness summary loading and export.")
