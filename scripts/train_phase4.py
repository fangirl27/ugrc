"""Phase 4, step 3: train the selected candidate with five training seeds (D-054)
and the narrow-train diagnostic run (D-057).

    python scripts/train_phase4.py --workers 2

Needs configs/phase4_selection.yaml. Runs resume from their checkpoints if cut off and
finished runs are skipped. Final models are copied to models/phase4/ (tracked in git),
together with a manifest holding their SHA-256, so the test evaluation can be rerun on
any machine without retraining.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from bench import phase4 as p4
from bench.experiment import load_scenario
from bench.rl.train import fixed_source, random_source, train

ROOT = Path(__file__).resolve().parents[1]


def _job(spec: tuple[str, int]) -> dict:
    kind, seed = spec
    cfg4 = p4.load()
    cand = p4.selected_candidate(cfg4)
    base = p4.base_config()
    if kind == "final":
        src = random_source(base, cfg4, seed)
    else:
        src = fixed_source(base, tuple(load_scenario(n) for n in cfg4.raw["narrow"]["scenarios"]), seed)
    path = train(cfg4, cand, seed, src, kind)
    p4.MODELS.mkdir(parents=True, exist_ok=True)
    dst = p4.MODELS / p4.model_name(kind, cand, seed)
    shutil.copyfile(path, dst)
    meta = json.loads((path.parent / "meta.json").read_text())
    return {"kind": kind, "seed": seed, "file": dst.name, "sha256": hashlib.sha256(dst.read_bytes()).hexdigest(),
            "run": path.parent.name, "timesteps": meta.get("timesteps_done"), "episodes": meta.get("episodes_seen"),
            "resumed": len(meta.get("resumes", [])) > 0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    cfg4 = p4.load()
    sel = p4.load_selection()
    if sel["phase4_config_hash"] != cfg4.hash:
        raise SystemExit("configs/phase4.yaml changed after selection")
    specs = [("final", int(s)) for s in cfg4.raw["final"]["training_seeds"]] + [("narrow", int(cfg4.raw["narrow"]["seed"]))]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        out = list(ex.map(_job, specs))
    gate_src = ROOT / sel["gate"]["model"]
    if gate_src.exists():
        gcand = cfg4.candidate(cfg4.raw["gate"]["candidate"])
        dst = p4.MODELS / p4.model_name("gate", gcand, int(cfg4.raw["gate"]["seed"]))
        shutil.copyfile(gate_src, dst)
        out.append({"kind": "gate", "seed": int(cfg4.raw["gate"]["seed"]), "file": dst.name,
                    "sha256": hashlib.sha256(dst.read_bytes()).hexdigest(), "run": gate_src.parent.name,
                    "timesteps": cfg4.timesteps, "episodes": None, "resumed": False})
    manifest = {"phase4_config_hash": cfg4.hash, "candidate": sel["selected"], "models": out}
    (p4.MODELS / "manifest.json").write_text(json.dumps(manifest, indent=2))
    for o in out:
        print(f"  {o['file']}  {o['timesteps']:,} steps  {o['episodes']:,} episodes  resumed={o['resumed']}")


if __name__ == "__main__":
    main()
