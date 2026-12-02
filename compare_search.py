"""Dijkstra (uniform-cost search) vs A* on the v2 benchmark corpus.

For every case we take pairs of interesting nodes (station nodes and van start
nodes), search a path with both algorithms, for both objectives ("distance" and
"time") and both with and without the road closures of the case, and check that
A* returns a path of exactly the same cost as Dijkstra while expanding fewer
nodes.  Optionally (--solver) the full solver is also run with each algorithm
and the total number of expanded nodes during solving is compared.

Usage:
    python compare_search.py               # path-level comparison, all cases
    python compare_search.py --pairs 30    # pairs sampled per case
    python compare_search.py --solver 60   # + full solver on 60 cases
Writes v2-results/search_comparison.json.
"""
import argparse
import json
import random
from pathlib import Path
from statistics import mean
from time import perf_counter

import solver_v2
from solver_v2 import Router

ROOT = Path(__file__).resolve().parent


def path_cost(router, edge_ids, objective):
    km = sum(router.edges[e]["distance_km"] for e in edge_ids)
    minutes = sum(router.edges[e]["travel_minutes"][router.period] for e in edge_ids)
    return (km, minutes) if objective == "distance" else (minutes, km)


def compare_case(case, pairs_per_case, rng):
    nodes = sorted({s["node_id"] for s in case["stations"]} | {t["start_node_id"] for t in case["trucks"]})
    pairs = [(a, b) for a in nodes for b in nodes if a != b]
    rng.shuffle(pairs)
    pairs = pairs[:pairs_per_case]
    routers = {alg: Router(case, alg) for alg in ("dijkstra", "astar")}
    closures = [frozenset(), routers["astar"].closed(float("inf"))]
    stats = {alg: dict(expanded=0, seconds=0.) for alg in routers}
    queries = mismatches = unreachable = 0
    for closed in closures:
        for objective in ("distance", "time"):
            for a, b in pairs:
                results = {}
                for alg, router in routers.items():
                    before = router.expanded
                    start = perf_counter()
                    try:
                        path = router.path(a, b, closed, objective)
                    except ValueError:
                        path = None
                    stats[alg]["seconds"] += perf_counter()-start
                    stats[alg]["expanded"] += router.expanded-before
                    results[alg] = path
                if results["dijkstra"] is None or results["astar"] is None:
                    unreachable += 1
                    if (results["dijkstra"] is None) != (results["astar"] is None):
                        mismatches += 1
                    continue
                queries += 1
                cd = path_cost(routers["dijkstra"], results["dijkstra"], objective)
                ca = path_cost(routers["astar"], results["astar"], objective)
                if abs(cd[0]-ca[0]) > 1e-6 or abs(cd[1]-ca[1]) > 1e-6:
                    mismatches += 1
    return dict(id=case["id"], difficulty=case["difficulty"], nodes=len(case["nodes"]),
                queries=queries, unreachable=unreachable, mismatches=mismatches,
                has_coords=bool(routers["astar"].coords),
                dijkstra_expanded=stats["dijkstra"]["expanded"], astar_expanded=stats["astar"]["expanded"],
                dijkstra_ms=stats["dijkstra"]["seconds"]*1000, astar_ms=stats["astar"]["seconds"]*1000)


def solver_run(case, algorithm):
    """Run the full solver with the given algorithm, return (distance, makespan, expanded, ms)."""
    created = []

    class Recording(Router):
        def __init__(self, c, alg=None):
            super().__init__(c, algorithm)
            created.append(self)

    original = solver_v2.Router
    solver_v2.Router = Recording
    try:
        start = perf_counter()
        _, _, metrics, _, _ = solver_v2.solve(case)
        ms = (perf_counter()-start)*1000
    finally:
        solver_v2.Router = original
    return metrics["distance_km"], metrics["makespan_minutes"], sum(r.expanded for r in created), ms


def summarise(rows, keys):
    out = []
    for level in sorted({r["difficulty"] for r in rows}):
        sel = [r for r in rows if r["difficulty"] == level]
        out.append(dict(difficulty=level, cases=len(sel), **{k: sum(r[k] for r in sel) for k in keys}))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", type=int, default=40, help="node pairs sampled per case (default 40)")
    parser.add_argument("--solver", type=int, default=0, help="also run the full solver on N cases")
    args = parser.parse_args()

    manifest = json.loads((ROOT/"benchmarks_v2/manifest.json").read_text())
    cases = [json.loads((ROOT/"benchmarks_v2"/e["file"]).read_text()) for e in manifest["cases"]]

    rng = random.Random(2026)
    rows = [compare_case(case, args.pairs, rng) for case in cases]
    summary = summarise(rows, ("queries", "mismatches", "dijkstra_expanded", "astar_expanded", "dijkstra_ms", "astar_ms"))
    for s in summary:
        s["expanded_reduction_pct"] = 100*(1-s["astar_expanded"]/s["dijkstra_expanded"]) if s["dijkstra_expanded"] else 0.
        s["avg_dijkstra_expanded_per_query"] = s["dijkstra_expanded"]/s["queries"] if s["queries"] else 0.
        s["avg_astar_expanded_per_query"] = s["astar_expanded"]/s["queries"] if s["queries"] else 0.

    print(f"{'level':8} {'cases':>5} {'queries':>8} {'mismatch':>8} {'Dijkstra/q':>10} {'A*/q':>7} {'saved':>7} {'Dijk ms':>8} {'A* ms':>8}")
    for s in summary:
        print(f"{s['difficulty']:8} {s['cases']:5} {s['queries']:8} {s['mismatches']:8} "
              f"{s['avg_dijkstra_expanded_per_query']:10.1f} {s['avg_astar_expanded_per_query']:7.1f} "
              f"{s['expanded_reduction_pct']:6.1f}% {s['dijkstra_ms']:8.0f} {s['astar_ms']:8.0f}")

    solver_rows = []
    if args.solver:
        sample = random.Random(7).sample(cases, min(args.solver, len(cases)))
        for case in sample:
            d = solver_run(case, "dijkstra")
            a = solver_run(case, "astar")
            solver_rows.append(dict(id=case["id"], difficulty=case["difficulty"],
                                    dijkstra_km=d[0], astar_km=a[0], dijkstra_min=d[1], astar_min=a[1],
                                    dijkstra_expanded=d[2], astar_expanded=a[2], dijkstra_ms=d[3], astar_ms=a[3],
                                    same_result=abs(d[0]-a[0]) < 1e-6 and abs(d[1]-a[1]) < 1e-6))
        same = sum(r["same_result"] for r in solver_rows)
        de, ae = sum(r["dijkstra_expanded"] for r in solver_rows), sum(r["astar_expanded"] for r in solver_rows)
        print(f"\nFull solver on {len(solver_rows)} cases: identical distance & makespan in {same}/{len(solver_rows)}; "
              f"expanded nodes Dijkstra {de}, A* {ae} ({100*(1-ae/de):.1f}% fewer)")

    out = ROOT/"v2-results"/"search_comparison.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(dict(summary=summary, cases=rows, solver=solver_rows), indent=2))
    print(f"\nSaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()