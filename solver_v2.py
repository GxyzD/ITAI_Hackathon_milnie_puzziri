"""Distance-first greedy construction, pair-level local search, (1+lambda)-ES and uniform-cost road search."""
import argparse
from copy import deepcopy
from heapq import heappop, heappush
import json
from pathlib import Path
import random

from benchmarks_v2.benchmark import evaluate, greedy, validate_case

# The brief (Week 14, slide 23) asks to minimise the total distance travelled by
# all vans, so distance is the primary term.  Makespan stays configurable as a
# secondary term: with MAKESPAN_WEIGHT = 0 the score is pure distance, and the
# lexicographic (distance, makespan) tie-break in solve() decides equal-distance
# plans in favour of the lower makespan.
DISTANCE_WEIGHT = 1.0
MAKESPAN_WEIGHT = 0.0

# Construction is still distance-per-scooter driven, but penalise overloading a
# single van.  Without this a van can collect dozens of tiny pairs.
CONSTRUCTION_WORKLOAD_WEIGHT = 0.35
CONSTRUCTION_STOP_PENALTY = 0.02

# Local search / (1+lambda)-ES budget.  The search is deterministic for a given
# case because the ES random generator is seeded with the case id.
MAX_SEARCH_EVALUATIONS = 250
LOCAL_SEARCH_IMPROVEMENTS = 40
ES_ROUNDS = 20
ES_LAMBDA = 3
ES_STALE_ROUNDS = 6

# Visit merging (multi-pickup / multi-drop) after the pair-level search.
MERGE_VISITS = True
MERGE_EVALUATIONS = 300

# Road search algorithm: "astar" (default) or "dijkstra" (uniform-cost search).
# Both return the same optimal path; A* expands fewer nodes thanks to the heuristic.
SEARCH_ALGORITHM = "astar"

class Router:
    def __init__(self, case, algorithm=None):
        self.period = case["period"]
        self.algorithm = algorithm or SEARCH_ALGORITHM
        self.edges = {e["id"]: e for e in case["edges"]}
        self.adj = {n["id"]: [] for n in case["nodes"]}
        for edge in case["edges"]:
            self.adj[edge["from"]].append(edge)
        self.events = sorted(case["events"], key=lambda e: e["at_minute"])
        self.cache = {}
        # Statistics for the Dijkstra vs A* comparison (cache hits are not counted).
        self.searches = 0
        self.expanded = 0
        # A* heuristic data.  Straight-line distance never exceeds the road
        # distance of an edge (checked on the whole corpus), so
        #   h_distance(n) = euclid(n, goal)                 -- admissible & consistent
        #   h_time(n)     = euclid(n, goal) / max_speed     -- admissible & consistent
        # where max_speed is the fastest km/min of any edge in this period.
        # Cases without coordinates fall back to h = 0, i.e. plain Dijkstra.
        self.coords = {n["id"]: (n["x_km"], n["y_km"]) for n in case["nodes"]
                       if "x_km" in n and "y_km" in n}
        if len(self.coords) != len(case["nodes"]):
            self.coords = {}
        speeds = [e["distance_km"]/e["travel_minutes"][self.period]
                  for e in case["edges"] if e["travel_minutes"][self.period] > 0]
        self.max_speed = max(speeds, default=0.)

    def heuristic(self, node, end, objective):
        if self.algorithm != "astar" or not self.coords:
            return 0.
        (x1, y1), (x2, y2) = self.coords[node], self.coords[end]
        straight = ((x1-x2)**2+(y1-y2)**2)**.5
        if objective == "distance":
            return straight
        return straight/self.max_speed if self.max_speed > 0 else 0.

    def closed(self, minute):
        return frozenset(eid for event in self.events if event["at_minute"] <= minute+1e-9
                         for eid in event["edge_ids"])

    def path(self, start, end, closed, objective):
        key = start, end, closed, objective
        if key in self.cache:
            return self.cache[key]
        # Queue entries: (f = g_primary + h, g_secondary, g_primary, node).
        # The cost is lexicographic (primary, secondary); h only bounds the
        # primary term, so with h = 0 this is exactly the old uniform-cost search.
        self.searches += 1
        queue = [(self.heuristic(start, end, objective), 0., 0., start)]
        best, parent = {start: (0., 0.)}, {}
        while queue:
            _, secondary, primary, node = heappop(queue)
            if (primary, secondary) != best[node]:
                continue
            self.expanded += 1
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
                    heappush(queue, (cost[0]+self.heuristic(following, end, objective),
                                     cost[1], cost[0], following))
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
                        score = ((approach+outward)/quantity
                                 + CONSTRUCTION_WORKLOAD_WEIGHT*finish/case["deadline_minutes"]
                                 + CONSTRUCTION_STOP_PENALTY*len(stops[tid]))
                        candidates.append((score, finish, tid, source, quantity))
            if not candidates:
                raise ValueError("Construction cannot finish within the deadline")
            _, finish, tid, source, quantity = min(candidates)
            stops[tid].extend([dict(station_id=source,pickup=quantity),dict(station_id=dest,drop=quantity)])
            balance[source] -= quantity
            balance[dest] += quantity
            pos[tid], times[tid] = stations[dest]["node_id"], finish
    return {"routes": [dict(truck_id=tid,stops=route) for tid,route in stops.items() if route]}


def _routes_from_plan(plan, truck_ids):
    """Convert a stop plan into per-truck lists of atomic pickup/drop pairs."""
    routes = {tid: [] for tid in truck_ids}
    for route in plan["routes"]:
        stops = route["stops"]
        if len(stops) % 2:
            raise ValueError("Stops must form pickup/drop pairs")
        routes[route["truck_id"]] = [stops[i:i+2] for i in range(0, len(stops), 2)]
    return routes

def _plan_from_routes(routes, truck_ids):
    return {"routes": [
        {"truck_id": tid, "stops": [stop for pair in routes[tid] for stop in pair]}
        for tid in truck_ids if routes[tid]
    ]}

def _copy_routes(routes):
    return {tid: [list(pair) for pair in pairs] for tid, pairs in routes.items()}

def _route_swaps(routes, truck_ids):
    for i in range(len(truck_ids)):
        for j in range(i+1, len(truck_ids)):
            left, right = truck_ids[i], truck_ids[j]
            if routes[left] == routes[right]:
                continue
            candidate = _copy_routes(routes)
            candidate[left], candidate[right] = candidate[right], candidate[left]
            yield _plan_from_routes(candidate, truck_ids)

def _relocates(routes, truck_ids):
    """Move a pickup/drop pair, longest routes first, shortest targets first."""
    source_order = sorted(truck_ids, key=lambda tid: len(routes[tid]), reverse=True)
    target_order = sorted(truck_ids, key=lambda tid: len(routes[tid]))
    for src in source_order:
        for a in range(len(routes[src])):
            for dst in target_order:
                if dst == src:
                    continue
                for b in range(len(routes[dst]) + 1):
                    candidate = _copy_routes(routes)
                    pair = candidate[src].pop(a)
                    candidate[dst].insert(b, pair)
                    yield _plan_from_routes(candidate, truck_ids)

def _reorders(routes, truck_ids):
    for tid in truck_ids:
        size = len(routes[tid])
        if size < 2:
            continue
        for a in range(size):
            for b in range(size):
                if a == b:
                    continue
                candidate = _copy_routes(routes)
                pair = candidate[tid].pop(a)
                candidate[tid].insert(b, pair)
                yield _plan_from_routes(candidate, truck_ids)

def _pair_swaps(routes, truck_ids):
    for i, src in enumerate(truck_ids):
        for j in range(i, len(truck_ids)):
            dst = truck_ids[j]
            for a in range(len(routes[src])):
                start = a + 1 if src == dst else 0
                for b in range(start, len(routes[dst])):
                    candidate = _copy_routes(routes)
                    candidate[src][a], candidate[dst][b] = candidate[dst][b], candidate[src][a]
                    yield _plan_from_routes(candidate, truck_ids)

def _reversals(routes, truck_ids):
    for tid in truck_ids:
        size = len(routes[tid])
        for a in range(size):
            for b in range(a+1, size):
                candidate = _copy_routes(routes)
                candidate[tid][a:b+1] = reversed(candidate[tid][a:b+1])
                yield _plan_from_routes(candidate, truck_ids)

def _neighborhood(routes, truck_ids):
    """Round-robin the move families so no single family exhausts the budget."""
    generators = [
        _route_swaps(routes, truck_ids),
        _relocates(routes, truck_ids),
        _reorders(routes, truck_ids),
        _pair_swaps(routes, truck_ids),
        _reversals(routes, truck_ids),
    ]
    while generators:
        for generator in list(generators):
            try:
                yield next(generator)
            except StopIteration:
                generators.remove(generator)

def _random_relocate(routes, truck_ids, rng):
    sources = [tid for tid in truck_ids if routes[tid]]
    if not sources:
        return
    src = rng.choice(sources)
    a = rng.randrange(len(routes[src]))
    pair = routes[src].pop(a)
    dst = rng.choice(truck_ids)
    routes[dst].insert(rng.randint(0, len(routes[dst])), pair)

def _random_pair_swap(routes, truck_ids, rng):
    pairs = [(tid, i) for tid in truck_ids for i in range(len(routes[tid]))]
    if len(pairs) < 2:
        return
    (left, a), (right, b) = rng.sample(pairs, 2)
    routes[left][a], routes[right][b] = routes[right][b], routes[left][a]

def _random_reverse(routes, truck_ids, rng):
    candidates = [tid for tid in truck_ids if len(routes[tid]) >= 2]
    if not candidates:
        return
    tid = rng.choice(candidates)
    a, b = sorted(rng.sample(range(len(routes[tid])), 2))
    routes[tid][a:b+1] = reversed(routes[tid][a:b+1])

def _random_route_swap(routes, truck_ids, rng):
    if len(truck_ids) < 2:
        return
    left, right = rng.sample(truck_ids, 2)
    routes[left], routes[right] = routes[right], routes[left]

def _random_mutant(routes, truck_ids, rng):
    candidate = _copy_routes(routes)
    for _ in range(rng.randint(1, 3)):
        roll = rng.random()
        if roll < 0.55:
            _random_relocate(candidate, truck_ids, rng)
        elif roll < 0.75:
            _random_pair_swap(candidate, truck_ids, rng)
        elif roll < 0.9:
            _random_reverse(candidate, truck_ids, rng)
        else:
            _random_route_swap(candidate, truck_ids, rng)
    return _plan_from_routes(candidate, truck_ids)

def _loads_ok(stops, initial_load, capacity):
    load = initial_load
    for stop in stops:
        load += stop.get("pickup", 0)-stop.get("drop", 0)
        if load < 0 or load > capacity:
            return False
    return True

def _merge_candidates(plan, trucks):
    """Visit-merge neighbourhood (multi-pickup / multi-drop).

    The pair representation forces a van to be empty after every pickup->drop
    pair, so it often drives A->B->A->C.  If a station is visited twice by the
    same van with only pickups (or only drops), move the whole quantity to one
    of the two visits and delete the other one.  The van then carries scooters
    for several destinations at once (A->B->C), which by the triangle
    inequality never makes the road distance longer.  Capacity is checked here,
    stock and the deadline are checked by evaluate() in consider().
    """
    for r, route in enumerate(plan["routes"]):
        stops, truck = route["stops"], trucks[route["truck_id"]]
        for p in range(len(stops)):
            for q in range(p+1, len(stops)):
                a, b = stops[p], stops[q]
                if a["station_id"] != b["station_id"]:
                    continue
                for kind, other in (("pickup", "drop"), ("drop", "pickup")):
                    if a.get(other, 0) or b.get(other, 0) or not a.get(kind, 0) or not b.get(kind, 0):
                        continue
                    for keep, remove in ((p, q), (q, p)):
                        new_stops = [dict(s) for s in stops]
                        new_stops[keep][kind] += new_stops[remove][kind]
                        del new_stops[remove]
                        if _loads_ok(new_stops, truck.get("initial_load", 0), truck["capacity"]):
                            candidate = deepcopy(plan)
                            candidate["routes"][r]["stops"] = new_stops
                            yield candidate

def solve(case):
    validate_case(case)
    router = Router(case)
    truck_ids = [truck["id"] for truck in case["trucks"]]
    baseline_plan = greedy(case)
    baseline, baseline_log = explicit(case, baseline_plan, router, "time")
    baseline_metrics = evaluate(case, baseline)
    distance_reference = max(baseline_metrics["distance_km"], 1e-9)
    makespan_reference = max(baseline_metrics["makespan_minutes"], 1e-9)

    def normalized_score(metrics):
        """Lower is better; metrics are scaled by the greedy baseline for this case."""
        return (DISTANCE_WEIGHT*metrics["distance_km"]/distance_reference
                + MAKESPAN_WEIGHT*metrics["makespan_minutes"]/makespan_reference)

    best = None
    evaluations = 0
    def consider(plan):
        nonlocal best, evaluations
        evaluations += 1
        for objective in ("distance", "time"):
            try:
                solution, log = explicit(case, plan, router, objective)
                metrics = evaluate(case, solution)
            except ValueError:
                continue
            if metrics["complete"]:
                key = (normalized_score(metrics),
                       metrics["distance_km"], metrics["makespan_minutes"])
                if best is None or key < best[0]:
                    best = key, deepcopy(plan), solution, log, metrics
    consider(baseline_plan)
    try:
        consider(construct(case, router))
    except ValueError:
        pass
    if best is None:
        raise ValueError("No complete feasible solution found")
    def local_search(limit=MAX_SEARCH_EVALUATIONS):
        """First-improvement local search over pair-level VRP moves."""
        routes = _routes_from_plan(best[1], truck_ids)
        improvements = 0
        while improvements < LOCAL_SEARCH_IMPROVEMENTS and evaluations < limit:
            before = best[0]
            for candidate in _neighborhood(routes, truck_ids):
                if evaluations >= limit:
                    return
                consider(candidate)
                if best[0] < before:
                    improvements += 1
                    routes = _routes_from_plan(best[1], truck_ids)
                    break
            else:
                break

    # Reserve evaluations for ES before the first local-search pass.
    # Unused ES allowance goes to the final local-search pass.
    es_budget = min(ES_ROUNDS * ES_LAMBDA,
                    max(0, MAX_SEARCH_EVALUATIONS - evaluations))
    local_search(MAX_SEARCH_EVALUATIONS - es_budget)

    # (1+lambda)-ES: sample mutants of the incumbent, keep the best.  This is
    # the combinatorial analogue of the accept-if-better ES from Week 9.
    rng = random.Random(f"es:{case['id']}")
    stale = 0
    for _ in range(ES_ROUNDS):
        if evaluations >= MAX_SEARCH_EVALUATIONS:
            break
        base_routes = _routes_from_plan(best[1], truck_ids)
        before = best[0]
        for _ in range(ES_LAMBDA):
            if evaluations >= MAX_SEARCH_EVALUATIONS:
                break
            consider(_random_mutant(base_routes, truck_ids, rng))
        if best[0] < before:
            stale = 0
        else:
            stale += 1
            if stale >= ES_STALE_ROUNDS:
                break

    if evaluations < MAX_SEARCH_EVALUATIONS:
        local_search()

    # Post-optimisation: merge repeated visits so a van can carry scooters
    # from several pickups / to several drops (leaves the pair representation,
    # so it runs after the pair-level search).  First-improvement hill climbing.
    if MERGE_VISITS:
        trucks = {t["id"]: t for t in case["trucks"]}
        budget = evaluations+MERGE_EVALUATIONS
        improved = True
        while improved and evaluations < budget:
            improved = False
            before = best[0]
            for candidate in _merge_candidates(best[1], trucks):
                if evaluations >= budget:
                    break
                consider(candidate)
                if best[0] < before:
                    improved = True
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