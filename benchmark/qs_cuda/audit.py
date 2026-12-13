"""Rebuild runs.csv from the separate 2026-12-13 TW QS validation archive."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

UUID = "GPU-33fb1f18-5e00-a018-72c3-a79b18009ece"
TI_HASH = {
    "strebelle": "bb04f7346a89eb8f4bf1dbde6fa869590abc5ead855d88f5ca13e02a5ccc4dd6",
    "fold": "9631419ac73b2f668974c1b076b311e5130de8d80d6c994d44a348170ad4ca20",
    "stone": "f73714505c4f1c55c383462b53d936b03dffd7ffdd653fcd6c09983748fdfbff",
}
BUILDS = {
    ("19614363dd27", "537442699e9a"): "original",
    ("6b14e958bec9", "f65a14269c82"): "fix1",
    ("f5e06ed00b36", "5639210bd38e"): "fix2",
    ("bb34fcf02df6", "8d5caaa5e0ac"): "signed",
}


def audit(path):
    def read(name):
        return json.loads((path / name).read_bytes())

    record = read("verified.json")
    for name, digest in record.pop("hashes").items():
        assert hashlib.sha256((path / name).read_bytes()).hexdigest() == digest, path / name
    assert record == read("result.json"), path
    config, checks = read("config.json"), read("audit.json")
    device = config["device"]
    assert device["uuid"] == UUID and device["cuda_ordinal"] == 0
    assert all(device[key].lower().endswith(":c8:00.0") for key in ("pci", "cuda_bus"))
    qs, plugin = (config["files"][key] for key in ("qs", "g2s_cuda.so"))
    build = BUILDS[qs[:12], plugin[:12]]
    meta = dict(v.split("=", 1) for v in (path / "meta.kv").read_text().splitlines() if "=" in v)
    assert meta["status"] == "success" and int(meta["duration_ms"]) == round(1000 * record["time_s"])
    assert 0 < record["time_s"] <= record["wall_s"]
    if "ti_hash" in record:
        image = "fold" if record["dim"] == 3 else "strebelle"
        assert record["ti_hash"] == TI_HASH["stone" if record["holes"] == 2 else image]

    samples = [json.loads(v) for v in (path / "monitor.jsonl").read_text().splitlines()]
    assert len(samples) == checks["samples"]
    assert max(s["gap_ms"] for s in samples) == checks["max_gap_ms"]
    worker = checks["worker"]
    assert set(map(int, samples[0]["pids"])) == set(checks["before"])
    assert set(map(int, samples[-1]["pids"])) == set(checks["after"])
    foreign = [x for x in checks["activity"] if x["pid"] != worker and (x["sm"] or x["mem"])]
    assert foreign == checks["positive_foreign"]
    own = [x["sm"] for x in checks["activity"] if x["pid"] == worker]
    assert max(own, default=0) == checks["peak_worker_sm"]
    residents = {int(p) for s in samples for p in s["pids"]} - {worker}
    reasons = []
    if residents != set(checks["before"]) or residents != set(checks["after"]):
        reasons.append("resident")
    if checks["max_gap_ms"] >= 100:
        reasons.append("gap")
    if checks["positive_foreign"]:
        reasons.append("foreign")
    if record["cuda_workers"]:
        assert checks["names"][str(worker)] == "qs" and checks["mapped"]
        assert checks["gpu_sim_samples"] > 0 and checks["peak_worker_sm"] > 0
        if build != "original":
            assert (path / "logs.log").read_text().splitlines()[0].count(UUID) == record["cuda_workers"]
    else:
        assert not checks["mapped"] and not checks["gpu_sim_samples"]
    active = [s for s in samples if s["stage"] in ("simulation_vector", "simulation_full")
              and "worker_ticks" in s]
    cores = None
    if len(active) >= 2:
        first, last = active[0], active[-1]
        busy = last["busy_ticks"] - first["busy_ticks"] - last["worker_ticks"] + first["worker_ticks"]
        cores = busy * 1e6 / (last["us"] - first["us"]) / config["tick_hz"]
    if cores is None or cores > 20:
        reasons.append("cpu")

    quality = record["quality"]
    case = quality.get("case", ("unconditional", "binary", "stone")[record["holes"]])
    if quality.get("gaps") and build != "original":
        assert quality["correct_centres"] == quality["gaps"]
        assert quality.get("correct_neighbours") == quality.get("face_neighbours")
    row = dict(run=path.name, build=build, case=case, dt=record["dt"],
               size=f'{record["side"]}^{record["dim"]}', workers=record["workers"],
               gpu=record["cuda_workers"], seed=record["seed"], n=quality.get("n", 32),
               k=quality.get("k", 1 if case == "stone" else 1.5),
               sim_s=record["time_s"], wall_s=round(record["wall_s"], 4),
               mean=round(record["fraction"], 7), gaps=quality.get("gaps", ""),
               centres=quality.get("correct_centres", ""), faces=quality.get("correct_neighbours", ""),
               total_faces=quality.get("face_neighbours", ""), sm=checks["peak_worker_sm"],
               other_cores=round(cores, 2) if cores is not None else "", max_gap_ms=checks["max_gap_ms"],
               foreign=len(checks["positive_foreign"]), timing=" ".join(reasons) or "clean",
               pid=worker, sim_hash=record["simulation_hash"], idx_hash=record["index_hash"],
               plugin=plugin, qs=qs)
    if (path / "stats.json").exists():
        stats = read("stats.json")
        for lag in ("1", "3", "6"):
            sim, ti = stats["sim"][lag], stats["ti"][lag]
            row["gamma" + lag] = round(mean(sim["gamma"]), 7)
            tv = [sum(abs(x-y) for x, y in zip(a, b))/2 for a, b in zip(sim["triples"], ti["triples"])]
            row["tv" + lag] = round(mean(tv), 7)
        row["agreement"] = round(1 - 2*row["gamma1"], 7)
    return row


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so that all audit assertions are enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="directory with one subdirectory per call")
    args = parser.parse_args()
    rows = [audit(p.parent) for p in sorted(args.runs.glob("*/verified.json"))]
    assert rows, "No verified calls found"
    by_name = {r["run"]: r for r in rows}
    for name in ("cat2", "cat3"):
        for key in ("sim_hash", "idx_hash"):
            assert by_name[name+"a"][key] == by_name[name+"r"][key]
    writer = csv.DictWriter(sys.stdout, fieldnames=dict.fromkeys(k for row in rows for k in row),
                            lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
