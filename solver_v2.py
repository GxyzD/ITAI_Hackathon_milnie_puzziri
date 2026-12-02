"""Greedy construction, hill climbing and uniform-cost road search for benchmark v2."""
import argparse
from copy import deepcopy
from heapq import heappop, heappush
import json
from pathlib import Path

from benchmarks_v2.benchmark import evaluate, greedy, validate_case

class Router:
    def __init__(self, case):
        self.period = case["period"]
        self.edges = {e["id"]: e for e in case["edges"]}
        self.adj = {n["id"]: [] for n in case["nodes"]}
        for edge in case["edges"]:
            self.adj[edge["from"]].append(edge)
        self.events = sorted(case["events"], key=lambda e: e["at_minute"])
        self.cache = {}

    def closed(self, minute):
        return frozenset(eid for event in self.events if event["at_minute"] <= minute+1e-9
                         for eid in event["edge_ids"])

    def path(self, start, end, closed, objective):
        key = start, end, closed, objective
        if key in self.cache:
            return self.cache[key]
        queue = [(0., 0., start)]
        best, parent = {start: (0., 0.)}, {}
        while queue:
            primary, secondary, node = heappop(queue)
            if (primary, secondary) != best[node]:
                continue
            if node == end:
                route = []
                while node != start:
                    edge = parent[node]
                    route.append(edge["id"])
                    node = edge["from"]
                result = list(reversed(route))
                self.cache[key] = result
                return result
            for edge in self.adj[node]:
                if edge["id"] in closed:
                    continue
                km, minutes = edge["distance_km"], edge["travel_minutes"][self.period]
                increment = (km, minutes) if objective == "distance" else (minutes, km)
                cost = primary+increment[0], secondary+increment[1]
                following = edge["to"]
                if cost < best.get(following, (float("inf"), float("inf"))):
                    best[following], parent[following] = cost, edge
                    heappush(queue, (*cost, following))
        raise ValueError("No accessible road path")

    def leg(self, start, end, minute, objective, truck, station):
        node, travelled, log = start, [], []
        remaining = self.path(node, end, self.closed(minute), objective).copy()
        while remaining:
            closed = self.closed(minute)
            blocked = closed.intersection(remaining)
            if blocked:
                replacement = self.path(node, end, closed, objective).copy()
                log.append(dict(at_minute=minute, truck_id=truck, node_id=node, station_id=station,
                                closed_edge_ids=sorted(blocked), old_edge_ids=remaining.copy(),
                                new_edge_ids=replacement.copy()))
                remaining = replacement
            edge = self.edges[remaining.pop(0)]
            travelled.append(edge["id"])
            minute += edge["travel_minutes"][self.period]
            node = edge["to"]
        return travelled, minute, log

def explicit(case, plan, router, objective):
    trucks = {t["id"]: t for t in case["trucks"]}
    stations = {s["id"]: s for s in case["stations"]}
    result, log = {"routes": []}, []
    for route in plan["routes"]:
        tid = route["truck_id"]
        node, minute, stops = trucks[tid]["start_node_id"], 0., []
        for stop in route["stops"]:
            target = stations[stop["station_id"]]["node_id"]
            edges, minute, events = router.leg(node, target, minute, objective, tid, stop["station_id"])
            stops.append({**stop, "edge_ids": edges})
            log.extend(events)
            node = target
        result["routes"].append(dict(truck_id=tid, stops=stops))
    return result, {"reroutes": sorted(log, key=lambda e: (e["at_minute"], e["truck_id"]))}

def construct(case, router):
    """Fill deficits by marginal kilometres per scooter, reserving stock globally."""
    stations = {s["id"]: s for s in case["stations"]}
    balance = {sid: s["available"]-s["target"] for sid,s in stations.items()}
    pos = {t["id"]: t["start_node_id"] for t in case["trucks"]}
    times = dict.fromkeys(pos, 0.)
    stops = {tid: [] for tid in pos}
    closed = router.closed(float("inf"))
    def cost(a,b):
        path = router.path(a,b,closed,"distance")
        return (sum(router.edges[e]["distance_km"] for e in path),
                sum(router.edges[e]["travel_minutes"][case["period"]] for e in path))
    for dest in sorted(balance, key=lambda sid: (balance[sid],sid)):
        while balance[dest] < 0:
            candidates = []
            for source in balance:
                if balance[source] <= 0:
                    continue
                origin = stations[source]["node_id"]
                outward, duration = cost(origin, stations[dest]["node_id"])
                for truck in case["trucks"]:
                    tid = truck["id"]
                    approach, travel = cost(pos[tid], origin)
                    finish = times[tid]+travel+duration
                    quantity = min(balance[source],-balance[dest],truck["capacity"])
                    if finish <= case["deadline_minutes"]:
                        candidates.append(((approach+outward)/quantity, finish, tid, source, quantity))
            if not candidates:
                raise ValueError("Construction cannot finish within the deadline")
            _, finish, tid, source, quantity = min(candidates)
            stops[tid].extend([dict(station_id=source,pickup=quantity),dict(station_id=dest,drop=quantity)])
            balance[source] -= quantity
            balance[dest] += quantity
            pos[tid], times[tid] = stations[dest]["node_id"], finish
    return {"routes": [dict(truck_id=tid,stops=route) for tid,route in stops.items() if route]}

def solve(case):
    validate_case(case)
    router = Router(case)
    baseline_plan = greedy(case)
    baseline, baseline_log = explicit(case, baseline_plan, router, "time")
    baseline_metrics = evaluate(case, baseline)
    best = None
    def consider(plan):
        nonlocal best
        for objective in ("distance", "time"):
            try:
                solution, log = explicit(case, plan, router, objective)
                metrics = evaluate(case, solution)
            except ValueError:
                continue
            key = metrics["distance_km"], metrics["makespan_minutes"]
            if metrics["complete"] and (best is None or key < best[0]):
                best = key, deepcopy(plan), solution, log, metrics
    consider(baseline_plan)
    try:
        consider(construct(case, router))
    except ValueError:
        pass
    if best is None:
        raise ValueError("No complete feasible solution found")
    # Hill climbing over whole-route assignments and adjacent pickup/delivery pairs.
    for _ in range(2):
        original = best
        plan = original[1]
        routes = plan["routes"]
        for i in range(len(routes)):
            for j in range(i+1,len(routes)):
                candidate = deepcopy(plan)
                candidate["routes"][i]["truck_id"], candidate["routes"][j]["truck_id"] = (
                    candidate["routes"][j]["truck_id"], candidate["routes"][i]["truck_id"])
                consider(candidate)
        for i, route in enumerate(routes):
            for j in range(0,len(route["stops"])-2,2):
                candidate = deepcopy(plan)
                sequence = candidate["routes"][i]["stops"]
                sequence[j:j+4] = sequence[j+2:j+4]+sequence[j:j+2]
                consider(candidate)
        if best is original:
            break
    return best[2], best[3], best[4], baseline, baseline_metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case",type=Path)
    parser.add_argument("--output",type=Path,default=Path("solution.json"))
    args = parser.parse_args()
    case = json.loads(args.case.read_text(encoding="utf-8-sig"))
    solution, log, metrics, _, _ = solve(case)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(solution,indent=2),encoding="utf-8")
    args.output.with_suffix(".reroutes.json").write_text(json.dumps(log,indent=2),encoding="utf-8")
    args.output.with_suffix(".metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in metrics.items() if k not in ("routes","final_stock")},indent=2))

