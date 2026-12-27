"""Calibrate output biases for the helper's default action pool using the C# simulator."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import re
import shutil
import subprocess

import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "fixtures"
ENGINE = ROOT / "bin/x64/Release/net10.0/Evaluate.dll"
STATS = DATA / "stats_habituelles_specialiste.json"
WORK = ROOT / "obj/tuning"
SOURCE = ROOT / "obj/continue"


def write_actor(folder, bias):
    folder.mkdir(exist_ok=True, parents=True)
    model = onnx.load(SOURCE / "policy.onnx")
    head = next(t for t in model.graph.initializer if t.name == "head.bias")
    head.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(head) + bias.astype("float32"), head.name))
    onnx.save(model, folder / "policy.onnx")
    shutil.copyfile(SOURCE / "vecnorm.json", folder / "vecnorm.json")


def score(i, delta, seed, n):
    folder = WORK / str(i)
    write_actor(folder, delta)
    result = subprocess.check_output(["dotnet", ENGINE, WORK / "recipes.json", STATS,
                                      str(n), str(seed), folder], text=True,
                                     env=dict(os.environ, PPO_POOL="default", PPO_RAW="0"))
    totals = re.findall(r"success=(\d+) target=(\d+)", result)
    assert len(totals) == 2, result
    return sum(2 * int(success) + int(target) for success, target in totals)


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True, parents=True)
    patterns = json.loads((DATA / "patterns_100.json").read_text(encoding="utf-8"))
    hard = [r for r in patterns if r["index"] in
            (69, 82, 92, 93, 94, 98, 102, 105, 107, 111, 114, 115, 118, 119, 120, 121,
             123, 125, 127, 129, 133, 134, 135, 136, 137, 139, 140, 141, 142, 143, 144,
             150, 151, 152, 153, 154, 155, 156, 157)]
    (WORK / "recipes.json").write_text(json.dumps(hard), encoding="utf-8")
    rng = np.random.default_rng(28347)
    mean = np.zeros(35)
    with ThreadPoolExecutor(5) as executor:
        for iteration in range(10):
            # Paired perturbations, fresh condition draws for each generation.
            noise = rng.normal(size=(8, 35)) * (0.75 * 0.88 ** iteration)
            noise[:, [2, 6, 16, 26, 29]] = 0
            population = np.clip(np.vstack([mean, mean + noise, mean - noise]), -2, 2)
            jobs = [executor.submit(score, i, d, 57100000 + 2000000 * iteration, 6)
                    for i, d in enumerate(population)]
            scores = np.array([job.result() for job in jobs])
            mean = population[np.argsort(-scores, kind="stable")[:4]].mean(axis=0)
            print(iteration, scores[0], scores.max(), flush=True)
            out = WORK / f"gen{iteration}"
            write_actor(out, mean)
            (out / "bias.json").write_text(json.dumps(mean.tolist()))
