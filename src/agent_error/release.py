"""Portable, test-locked release entry points; scientific implementations are reused."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

from agent_error.io import sha256, write_json, write_jsonl


def root_check():
    if not Path("manifests/split_manifest.csv").is_file():
        raise SystemExit("Run from the release repository root (containing manifests/).")


def copy_exact(source: Path, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if sha256(source) != sha256(destination):
            raise FileExistsError(f"Refusing to replace different existing file: {destination}")
    else:
        shutil.copy2(source, destination)


def initialize():
    """Materialize identical memberships without duplicating them in Git."""
    for stage in ("monitoring_selection", "final_consistency", "episode_relations"):
        for name in ("partitions.json", "partition_manifest.csv"):
            copy_exact(Path("manifests") / name, Path("results") / stage / name)
    print("Fixed memberships materialized; no data, fitting, calibration or evaluation.")


def allowed_raw_rows(raw: Path, membership: dict):
    """Use the established metadata-before-decoding contract; never decode held-out rows."""
    from agent_error.data import DOMAINS, trajectory_id
    for domain in DOMAINS:
        with (raw / domain / "test.jsonl").open() as stream:
            for line in stream:
                fields = {}
                for key in ("data_source", "query_index", "sample_index"):
                    matches = re.findall(r'"' + key + r'"\s*:\s*("[^"\\]*"|\d+)', line)
                    if len(matches) != 1:
                        raise ValueError("Ambiguous source metadata; do not decode this record")
                    fields[key] = json.loads(matches[0])
                tid = trajectory_id(fields)
                if tid not in membership:
                    continue
                row = json.loads(line)
                row["domain"] = domain
                assert trajectory_id(row) == tid
                yield row, line


def prepare_data(raw: Path):
    """Keep the original assignments; output only train/dev and their permitted raw rows."""
    from agent_error.data import extract_examples, trajectory_id, DOMAINS
    membership = {r["trajectory_id"]: r for r in csv.DictReader(Path("manifests/split_manifest.csv").open())
                  if r["split"] in ("train", "dev")}
    if raw.resolve() == Path("data/raw").resolve():
        raise ValueError("Use a separate upstream download directory; data/raw is the filtered output")
    output = Path("data/processed")
    if any(output.glob("*.jsonl")) or any(Path("data/raw").glob("*/test.jsonl")):
        raise FileExistsError("Use empty data/processed and filtered data/raw destinations")
    splits = {"train": [], "dev": []}
    seen = set()
    filtered = {domain: [] for domain in DOMAINS}
    for row, line in allowed_raw_rows(raw, membership):
        tid = trajectory_id(row); info = membership[tid]
        assert tid not in seen; seen.add(tid)
        filtered[row["domain"]].append(line)
        examples = extract_examples(row, history_window=3)
        for example in examples:
            example.update(split=info["split"], leakage_group_id=info["leakage_group_id"])
        splits[info["split"]].extend(examples)
    assert seen == set(membership)
    expected = json.loads(Path("reference_results/data/processed_manifest.json").read_text())
    output.mkdir(parents=True, exist_ok=True)
    for split, examples in splits.items():
        path = output / f"{split}.jsonl"; write_jsonl(path, examples)
        assert sha256(path) == expected["splits"][split]["sha256"], (split, "Pinned-source/preprocessing mismatch")
    for domain, lines in filtered.items():
        path = Path("data/raw") / domain / "test.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True); path.write_text("".join(lines))
    write_json(output / "release_manifest.json", {"splits": {s: {"examples": len(e), "sha256": sha256(output/f"{s}.jsonl")} for s,e in splits.items()},
               "original_test_materialized": False, "source_revision": "cd81f326aece8b0a3f6359e20df370690d3a98bf"})
    print({s: len(e) for s,e in splits.items()})


def cache_registry():
    """Record regenerated caches under compatibility paths without changing reference results."""
    from agent_error.representations import fingerprint
    config = json.loads(Path("configs/history_models.json").read_text())["encoder"]
    base = Path("artifacts/representations") / fingerprint(config)
    for split in ("train", "dev"):
        if not (base/f"{split}.npz").is_file(): raise FileNotFoundError(base/f"{split}.npz")
    memory = json.loads(Path("results/evidence_selection/memory_manifest.json").read_text())
    outputs = {
      "results/history_models/frozen_manifest.json": {"release_cache_registry": True, "encoder": config,
        "representation_hashes": {str(base/f"{s}.npz"):sha256(base/f"{s}.npz") for s in ("train","dev")}},
      "results/evidence_selection/frozen_shortlist.json": {"release_cache_registry": True,
        "note": "Compatibility metadata for regenerated caches; not the archived model shortlist.",
        "preprocessing": {"candidate_config": memory}},
    }
    for name, value in outputs.items():
        path=Path(name)
        if path.exists(): raise FileExistsError(path)
        write_json(path,value)
    print("Recorded actual regenerated cache hashes; archived manifests are unchanged.")


def check_artifacts(profile: str):
    manifest=json.loads(Path("manifests/external_artifacts.json").read_text())
    missing=[];changed=[];checked=0
    for item in manifest["files"]:
        if profile not in item["profiles"]: continue
        p=Path(item["path"])
        if not p.is_file():missing.append(str(p))
        elif sha256(p)!=item["sha256"]:changed.append(str(p))
        else:checked+=1
    print(json.dumps({"profile":profile,"verified":checked,"missing":missing,"hash_mismatch":changed},indent=2))
    if missing or changed:raise SystemExit(2)


def restore_artifacts(bundle: Path, profile: str):
    """Copy only declared, hash-checked authorized assets from an operator-supplied bundle."""
    manifest=json.loads(Path("manifests/external_artifacts.json").read_text())
    for item in manifest["files"]:
        if profile not in item["profiles"]:continue
        relative=Path(item["path"])
        if relative.is_absolute() or '..' in relative.parts:raise ValueError(relative)
        from agent_error.evidence.guard import forbidden_path
        if forbidden_path(relative):raise PermissionError(relative)
        source=bundle/relative
        if not source.is_file():raise FileNotFoundError(f"Missing declared asset: {relative}")
        if sha256(source)!=item["sha256"]:raise ValueError(f"Asset hash mismatch: {relative}")
        copy_exact(source,relative)
    check_artifacts(profile)


def tables():
    """Format archived aggregate values only; no prediction files or metrics recomputed."""
    import pandas as pd
    out=Path("build/tables");out.mkdir(parents=True,exist_ok=True)
    files={"archived_development":"reference_results/evidence_selection/development_summary.csv",
           "final_three_seed":"reference_results/final_consistency/pooled_summary.csv",
           "posthoc_five_seed":"reference_results/five_seed_robustness/pooled_summary.csv"}
    provenance={}
    for name,file in files.items():
        f=pd.read_csv(file,float_precision="round_trip")
        if "target" in f:f=f[f.target==.1].copy()
        f.to_csv(out/f"{name}.csv",index=False)
        if "family" in f:
            lines=[r"\begin{tabular}{lc}",r"\hline Model & Macro-F1 \\",r"\hline"]
            for row in f.to_dict("records"):
                label=row['family'].replace('_',r'\_')
                sd=row['macro_f1_sd'];cell=f"{row['macro_f1_mean']:.4f}"
                if pd.notna(sd):cell+=f" $\\pm$ {sd:.4f}"
                lines.append(label+" & "+cell+r" \\")
            lines += [r"\hline",r"\end{tabular}"]
            (out/f"{name}.tex").write_text("\n".join(lines)+"\n")
        provenance[file]=sha256(Path(file))
    contrasts=json.loads(Path("reference_results/five_seed_robustness/paired_intervals.json").read_text())
    write_json(out/'five_seed_contrasts.json',contrasts)
    write_json(out/'provenance.json',{'input_sha256':provenance,'metrics_recomputed':False,'test_payload_read':False})
    print(out)


def predict(candidate: str, partition: str, limit: int | None, output: Path):
    """Load one trusted recorded checkpoint; never fit, select or change thresholds."""
    import numpy as np
    import pandas as pd
    import torch
    reference=Path('reference_results/final_consistency')
    selected=json.loads((reference/'selection_manifest.json').read_text())
    matches=[c for c in selected['choices'] if c['candidate_id']==candidate]
    if len(matches)!=1:raise ValueError('Choose an exact candidate ID from the archived selection manifest')
    c=matches[0];checkpoint=Path(c['checkpoint'])
    if not checkpoint.is_file():raise FileNotFoundError(f"External checkpoint is absent: {checkpoint}; see docs/ARTIFACTS.md")
    if sha256(checkpoint)!=c['checkpoint_sha256']:raise ValueError('Checkpoint hash mismatch')
    if output.exists():raise FileExistsError(output)
    session=output.parent/(output.stem+'_provenance')
    if session.exists():raise FileExistsError(session)
    session.mkdir(parents=True)
    for name in ('partitions.json','partition_manifest.csv'):copy_exact(Path('manifests')/name,session/name)
    for name in ('feature_manifest.json','selection_manifest.json','calibration_manifest.json'):copy_exact(reference/name,session/name)
    os.environ['AFR_FINAL_RESULTS']=str(session)
    from agent_error.final_consistency.common import ScopedData
    data=ScopedData();data.validate();indices,examples=data.load(c['plan'],partition)
    if limit is not None:
        if limit<1:raise ValueError('limit must be positive')
        indices=indices[:limit];examples=examples[:limit]
    torch.set_num_threads(2)
    if c['family']=='L1':
        import joblib
        from agent_error.history_linear import linear_predict
        p=linear_predict(joblib.load(checkpoint),examples,None)
    elif c['family']=='GRU':
        from agent_error.history_neural import predict_checkpoint
        p=predict_checkpoint(checkpoint,data.u[indices],examples,'cpu')
    else:
        from agent_error.final_consistency.models import ComparisonWh,FeatureInputs,predict as forward
        cp=torch.load(checkpoint,map_location='cpu',weights_only=False)
        assert cp['fit_indices']==data.plans[c['plan']]['fit']
        assert cp['feature_manifest_sha256']==sha256(reference/'feature_manifest.json')
        model=ComparisonWh(c['family']);model.load_state_dict(cp['state'])
        inputs=FeatureInputs(data.u,cp['fit_indices'],c['family'],cp['scalers'])
        p=forward(model,inputs,indices)
    f=pd.DataFrame({'example_id':[e['example_id'] for e in examples],'prediction':p.argmax(1)-1})
    for j,label in enumerate([-1,0,1]):f[f'prob_{label}']=p[:,j].astype(np.float64)
    f.to_csv(output,index=False)
    write_json(session/'prediction_manifest.json',{'candidate_id':candidate,'checkpoint_sha256':sha256(checkpoint),
       'plan':c['plan'],'partition':partition,'steps':len(examples),'limited_fixture':limit is not None,
       'metrics_recomputed':False,'original_test_used':False})
    print(output)


def main():
    root_check()
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    for name in ('init','cache-registry','tables'):sub.add_parser(name)
    q=sub.add_parser('prepare-data');q.add_argument('--raw',type=Path,required=True)
    q=sub.add_parser('check-artifacts');q.add_argument('--profile',choices=['inference','reference_banks','three_seed','five_seed'],required=True)
    q=sub.add_parser('restore-artifacts');q.add_argument('--bundle',type=Path,required=True);q.add_argument('--profile',choices=['inference','reference_banks','three_seed','five_seed'],required=True)
    q=sub.add_parser('predict');q.add_argument('--candidate',required=True);q.add_argument('--partition',choices=['selection','calibration','evaluation'],default='selection');q.add_argument('--limit',type=int);q.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.command=='init':initialize()
    elif args.command=='prepare-data':prepare_data(args.raw)
    elif args.command=='cache-registry':cache_registry()
    elif args.command=='tables':tables()
    elif args.command=='check-artifacts':check_artifacts(args.profile)
    elif args.command=='restore-artifacts':restore_artifacts(args.bundle,args.profile)
    else:predict(args.candidate,args.partition,args.limit,args.output)


if __name__=='__main__':main()
