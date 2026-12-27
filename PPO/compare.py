"""Run from the PPO directory after building Evaluate.csproj in Release x64."""
import csv
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

DATA = "fixtures/"
PROFILES = [DATA + "stats_habituelles_specialiste.json", DATA + "stats_fixed.json"]
RUNS = [
    ("june", "baseline-june", "default", "1"),
    ("calibrated", "../Craftimizer/data", "default", "1"),
    ("helper", "../Craftimizer/data", "default", "0"),
    ("june_full", "baseline-june", "full", "1"),
    ("helper_full", "../Craftimizer/data", "full", "0"),
]


def evaluate(job):
    profile, (label, model, pool, raw) = job
    result = subprocess.check_output(
        ["dotnet", "bin/x64/Release/net10.0/Evaluate.dll", DATA + "patterns_100.json",
         profile, "50", "113000000", model],
        env=dict(os.environ, PPO_POOL=pool, PPO_RAW=raw), text=True)
    rows = re.findall(r"expert=(\w+) n=(\d+) success=(\d+) target=(\d+) steps=([\d.,]+) over29=(\d+)", result)
    if len(rows) != 2:
        raise ValueError(result)
    return [[label, profile.split("/")[-1], expert, n, success, target, steps.replace(",", "."), long]
            for expert, n, success, target, steps, long in rows]


if __name__ == "__main__":
    with ThreadPoolExecutor(5) as executor, open("results.csv", "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["version", "profile", "expert", "n", "success", "target", "steps", "over29"])
        for rows in executor.map(evaluate, [(p, r) for p in PROFILES for r in RUNS]):
            writer.writerows(rows)
            stream.flush()
            print(rows, flush=True)
