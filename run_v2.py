"""Verify the frozen v2 corpus and evaluate explicit-path solutions."""
import hashlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from solver_v2 import solve

ROOT = Path(__file__).resolve().parent
# The manifest hashes are over LF content; a Windows checkout with autocrlf
# rewrites the corpus to CRLF, so normalise line endings before hashing.
def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
def run():
    manifest = json.loads((ROOT/"benchmarks_v2/manifest.json").read_text())
    output = ROOT/"v2-results"
    output.mkdir(exist_ok=True)
    records = []
    for index, entry in enumerate(manifest["cases"]):
        source = ROOT/"benchmarks_v2"/entry["file"]
        assert digest(source) == entry["sha256"]
        case = json.loads(source.read_text())
        start = perf_counter()
        solution, log, metrics, baseline, base_metrics = solve(case)
        assert all("edge_ids" in stop for route in solution["routes"] for stop in route["stops"])
        assert metrics["complete"] and base_metrics["complete"]
        # The metrics route sheet must carry travel times for the judges.
        assert all(route["traversals"] and route["visits"] for route in metrics["routes"] if route["edge_ids"])
        record = dict(id=case["id"], difficulty=case["difficulty"],
                      distance_km=metrics["distance_km"], makespan_minutes=metrics["makespan_minutes"],
                      baseline_km=base_metrics["distance_km"], baseline_minutes=base_metrics["makespan_minutes"],
                      runtime_ms=(perf_counter()-start)*1000, complete=metrics["complete"])
        records.append(record)
        for suffix, data in [(".json",solution),(".reroutes.json",log),(".metrics.json",metrics)]:
            (output/(case["id"]+suffix)).write_text(json.dumps(data,separators=(",",":")),encoding="utf-8")
        if (index+1)%100==0:
            print(index+1, flush=True)
    summary = []
    for level in sorted({r["difficulty"] for r in records}):
        rows = [r for r in records if r["difficulty"]==level]
        summary.append(dict(difficulty=level,count=len(rows),**{
            k:mean(r[k] for r in rows) for k in ("distance_km","makespan_minutes","baseline_km","baseline_minutes","runtime_ms")}))
    (output/"report.json").write_text(json.dumps(dict(summary=summary,records=records),indent=2))
    print(json.dumps(summary,indent=2),flush=True)
if __name__=="__main__":
    run()

