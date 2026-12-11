"""Your code for the Robot branch: fill in every ``# BEGIN TODO n`` ... ``# END TODO n`` block.

Units: metres, seconds, radians. Angles counter-clockwise, ``yaw = 0`` along +x.
Grids are indexed ``occ[i, j]`` with ``i`` along x and ``j`` along y (see ``world.GridSpec``).

TODO 1  fk_2link, ik_2link                 arm kinematics (2 revolute joints)
TODO 2  inflate_grid, scan_to_grid         occupancy grid from a LiDAR scan
TODO 3  astar                              grid planner, 8-connected
TODO 4  rrt_star                           sampling planner
TODO 5  shortcut, path_curvature           smoothing and the curvature it leaves
TODO 6  pure_pursuit                       steering law for a unicycle
TODO 7  navigate                           closed loop: follow a path until goal / contact / timeout
Bonus   navigate_replan                    plan on your own LiDAR map and replan while driving
"""
from __future__ import annotations

import heapq
import math

import numpy as np

from .world import (DT, ROBOT_RADIUS, V_MAX, W_MAX, GridSpec, grid_segment_free, lidar_scan, resample,
                    unicycle_step, wrap)

__all__ = ["fk_2link", "ik_2link", "inflate_grid", "scan_to_grid", "astar", "rrt_star", "shortcut",
           "path_curvature", "pure_pursuit", "navigate", "navigate_replan"]


# ============================================================================ TODO 1 · arm kinematics
def fk_2link(q, l1: float = 0.4, l2: float = 0.3) -> np.ndarray:
    """Forward kinematics of a planar arm with two revolute joints, base at the origin.

    Args:
        q: Joint angles ``(q1, q2)``; ``q2`` is measured relative to link 1.
        l1, l2: Link lengths (m).

    Returns:
        End-effector position ``array([x, y])``.
    """
    # BEGIN TODO 1
    q1, q2 = float(q[0]), float(q[1])
    # elbow = l1 (cos q1, sin q1); link 2 points along the absolute angle q1 + q2
    return np.array([l1 * math.cos(q1) + l2 * math.cos(q1 + q2),
                     l1 * math.sin(q1) + l2 * math.sin(q1 + q2)])
    # END TODO 1


def ik_2link(x: float, y: float, l1: float = 0.4, l2: float = 0.3, elbow_up: bool = True):
    """Analytic inverse kinematics of the same arm.

    Returns:
        ``array([q1, q2])`` that reaches ``(x, y)``, or ``None`` if the point is out of reach.
        ``elbow_up=True`` picks the solution with ``q2 <= 0`` (elbow above the line base -> target for a target on +x).
        Both angles wrapped to ``[-pi, pi)``.
    """
    # BEGIN TODO 1
    # law of cosines: r^2 = l1^2 + l2^2 + 2 l1 l2 cos(q2)
    c2 = (x * x + y * y - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
    if c2 > 1.0 + 1e-9 or c2 < -1.0 - 1e-9:          # outside the annulus |l1 - l2| <= r <= l1 + l2
        return None
    c2 = min(1.0, max(-1.0, c2))
    q2 = math.acos(c2)                                 # in [0, pi]: elbow down
    if elbow_up:
        q2 = -q2                                       # mirror solution: elbow up, q2 <= 0
    # q1 = bearing of the target minus the angle that link 2 adds seen from the base
    q1 = math.atan2(y, x) - math.atan2(l2 * math.sin(q2), l1 + l2 * math.cos(q2))
    return np.array([float(wrap(q1)), float(wrap(q2))])
    # END TODO 1


# ============================================================================ TODO 2 · occupancy grid
def inflate_grid(occ, res: float, radius: float):
    """Grow every occupied cell by a disc of ``radius`` metres (a cell is occupied if its centre is within
    ``radius`` of an occupied cell centre). ``radius <= 0`` returns a copy."""
    # BEGIN TODO 2
    occ = np.asarray(occ, bool)
    out = occ.copy()
    if radius <= 0:
        return out
    k = int(math.floor(radius / res + 1e-9))           # disc half-width in cells
    nx, ny = occ.shape
    for di in range(-k, k + 1):
        for dj in range(-k, k + 1):
            if (di * di + dj * dj) * res * res > radius * radius + 1e-12:
                continue                               # offset outside the disc
            # out[i + di, j + dj] |= occ[i, j] for every (i, j) that stays inside the grid
            out[max(di, 0):nx + min(di, 0), max(dj, 0):ny + min(dj, 0)] |= \
                occ[max(-di, 0):nx - max(di, 0), max(-dj, 0):ny - max(dj, 0)]
    return out
    # END TODO 2


def scan_to_grid(ranges, angles, pose, spec: GridSpec, max_range: float = 6.0, inflate: float = 0.0, occ=None):
    """Mark the end point of every beam that hit something (``range < max_range``) as occupied, then inflate.

    Args:
        ranges, angles: From ``world.lidar_scan`` (angles relative to the robot heading).
        pose: Robot pose ``(x, y, yaw)`` at the time of the scan.
        spec: Grid geometry; end points outside the grid are ignored.
        inflate: Inflation radius (m) applied with ``inflate_grid``.
        occ: Optional existing grid (hits before inflation) to add to; it is not modified.

    Returns:
        ``(hits, occ_inflated)``: the raw hit grid (use it as ``occ`` for the next scan) and the inflated grid.
    """
    # BEGIN TODO 2
    ranges, angles = np.asarray(ranges, float), np.asarray(angles, float)
    hits = np.zeros(spec.shape, bool) if occ is None else np.asarray(occ, bool).copy()
    hit = ranges < max_range                           # max_range means "no return"
    a = pose[2] + angles[hit]                          # beam direction in the world frame
    px = pose[0] + ranges[hit] * np.cos(a)
    py = pose[1] + ranges[hit] * np.sin(a)
    # same cell rule as world.grid_segment_free: floor((x - x0) / res)
    i = np.floor((px - spec.x0) / spec.res).astype(int)
    j = np.floor((py - spec.y0) / spec.res).astype(int)
    inside = (i >= 0) & (j >= 0) & (i < spec.nx) & (j < spec.ny)
    hits[i[inside], j[inside]] = True
    return hits, inflate_grid(hits, spec.res, inflate)
    # END TODO 2


# ============================================================================ TODO 3 · A*
def astar(occ, start, goal):
    """A* on an 8-connected grid.

    Moves cost 1 (straight) or sqrt(2) (diagonal); a diagonal move is allowed only if both side cells are free
    (no corner cutting). Use an admissible heuristic (octile or Euclidean distance).

    Args:
        occ: Bool grid, ``True`` = blocked.
        start, goal: Cells ``(i, j)``.

    Returns:
        ``(path, n_expanded)``: list of cells from start to goal inclusive (``None`` if no path or if start/goal
        is blocked or outside the grid) and the number of cells popped from the open list.
    """
    # BEGIN TODO 3
    occ = np.asarray(occ, bool)
    nx, ny = occ.shape
    start, goal = (int(start[0]), int(start[1])), (int(goal[0]), int(goal[1]))

    def free(c):
        return 0 <= c[0] < nx and 0 <= c[1] < ny and not occ[c]

    if not free(start) or not free(goal):
        return None, 0

    sq2 = math.sqrt(2.0)

    def h(c):                                          # octile distance: exact on an empty 8-connected grid
        dx, dy = abs(c[0] - goal[0]), abs(c[1] - goal[1])
        return max(dx, dy) + (sq2 - 1.0) * min(dx, dy)

    moves = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
             (1, 1, sq2), (1, -1, sq2), (-1, 1, sq2), (-1, -1, sq2)]
    g = {start: 0.0}
    parent = {start: None}
    closed = set()
    tie = 0                                            # FIFO tie-break so the heap never compares cells
    open_heap = [(h(start), tie, start)]
    n_expanded = 0
    while open_heap:
        _, _, cur = heapq.heappop(open_heap)
        if cur in closed:                              # stale entry (a cheaper copy was already popped)
            continue
        closed.add(cur)
        n_expanded += 1
        if cur == goal:
            path = []
            while cur is not None:
                path.append(cur)
                cur = parent[cur]
            return path[::-1], n_expanded
        for di, dj, cost in moves:
            nb = (cur[0] + di, cur[1] + dj)
            if nb in closed or not free(nb):
                continue
            if di and dj and (occ[cur[0] + di, cur[1]] or occ[cur[0], cur[1] + dj]):
                continue                               # diagonal would cut a blocked corner
            ng = g[cur] + cost
            if ng < g.get(nb, math.inf):
                g[nb], parent[nb] = ng, cur
                tie += 1
                heapq.heappush(open_heap, (ng + h(nb), tie, nb))
    return None, n_expanded
    # END TODO 3


# ============================================================================ TODO 4 · RRT*
def rrt_star(is_free, start, goal, bounds, rng, n_iter: int = 1500, step: float = 0.5, radius: float = 1.0,
             goal_bias: float = 0.1, goal_tol: float = 0.3):
    """RRT* in the plane.

    Each iteration: sample a point (the goal with probability ``goal_bias``, else uniform in ``bounds``), steer
    from the nearest node at most ``step`` m towards it, and if ``is_free(nearest, new)``:
    choose the parent among the nodes within ``radius`` that gives the lowest cost-to-come through a free segment,
    then rewire those neighbours through the new node when that lowers their cost.
    Keep iterating after the goal is first reached (that is what makes it RRT*, not RRT).

    Args:
        is_free: ``is_free(a, b) -> bool`` for the straight segment ``a -> b``.
        start, goal: ``(x, y)``.
        bounds: ``(xmin, ymin, xmax, ymax)``.
        rng: ``np.random.Generator`` (use only this for randomness).
        goal_tol: A node within this distance of the goal with a free segment to it can finish the path.

    Returns:
        ``(path, info)``: ``path`` is an ``(N, 2)`` array from start to exactly ``goal`` (``None`` if not found);
        ``info = {"n_nodes": int, "cost": float (path length, inf if none), "first_iter": int or None}``
        where ``first_iter`` is the iteration at which the goal was first reached.
    """
    # BEGIN TODO 4
    start, goal = np.asarray(start, float)[:2], np.asarray(goal, float)[:2]
    lo, hi = np.array(bounds[:2], float), np.array(bounds[2:], float)
    nodes = np.zeros((n_iter + 1, 2))                  # preallocated: node k lives in nodes[k]
    nodes[0] = start
    parent, cost, children = [-1], [0.0], [[]]
    n = 1
    goal_nodes = []                                    # nodes that can finish with a free segment to the goal
    first_iter = None

    for it in range(n_iter):
        sample = goal if rng.random() < goal_bias else rng.uniform(lo, hi)
        d2 = np.sum((nodes[:n] - sample) ** 2, axis=1)
        near = int(np.argmin(d2))
        dist = math.sqrt(d2[near])
        new = sample.copy() if dist <= step else nodes[near] + (sample - nodes[near]) * (step / dist)
        if not is_free(nodes[near], new):
            continue

        dn = np.linalg.norm(nodes[:n] - new, axis=1)
        neigh = [int(k) for k in np.flatnonzero(dn <= radius)]
        # choose parent: lowest cost-to-come through a free segment (nearest is known free)
        best, best_cost = near, cost[near] + float(dn[near])
        for k in neigh:
            c = cost[k] + float(dn[k])
            if c < best_cost and k != near and is_free(nodes[k], new):
                best, best_cost = k, c
        new_id = n
        nodes[new_id] = new
        parent.append(best)
        cost.append(best_cost)
        children.append([])
        children[best].append(new_id)
        n += 1

        # rewire: route a neighbour through the new node when that is cheaper
        for k in neigh:
            if k == best:
                continue
            c = best_cost + float(dn[k])
            if c < cost[k] - 1e-12 and is_free(new, nodes[k]):
                children[parent[k]].remove(k)
                parent[k] = new_id
                children[new_id].append(k)
                delta = c - cost[k]
                stack = [k]                            # push the saving down the whole subtree
                while stack:
                    m = stack.pop()
                    cost[m] += delta
                    stack.extend(children[m])

        if np.linalg.norm(new - goal) <= goal_tol and is_free(new, goal):
            goal_nodes.append(new_id)
            if first_iter is None:
                first_iter = it

    if not goal_nodes:
        return None, {"n_nodes": n, "cost": math.inf, "first_iter": None}
    # best finishing node, using costs after all rewiring
    total = [cost[k] + float(np.linalg.norm(nodes[k] - goal)) for k in goal_nodes]
    end = goal_nodes[int(np.argmin(total))]
    chain = []
    k = end
    while k != -1:
        chain.append(nodes[k])
        k = parent[k]
    path = np.array(chain[::-1])
    if np.linalg.norm(path[-1] - goal) > 1e-12:
        path = np.vstack([path, goal])
    else:
        path[-1] = goal
    return path, {"n_nodes": n, "cost": float(min(total)), "first_iter": first_iter}
    # END TODO 4


# ============================================================================ TODO 5 · smoothing
def shortcut(path, is_free, rng, n_iter: int = 200):
    """Random shortcutting: pick two points on the path, and if the straight segment between them is free,
    replace everything in between by that segment. The first and last points never move.

    Returns:
        ``(N, 2)`` array, never longer than the input path.
    """
    # BEGIN TODO 5
    p = np.asarray(path, float).copy()
    for _ in range(n_iter):
        if len(p) <= 2:
            break
        i, j = sorted(int(v) for v in rng.integers(0, len(p), 2))
        if j - i < 2:                                  # nothing between them to remove
            continue
        if is_free(p[i], p[j]):
            p = np.vstack([p[:i + 1], p[j:]])          # triangle inequality: never longer
    return p
    # END TODO 5


def path_curvature(path, spacing: float = 0.05) -> np.ndarray:
    """Curvature (1/m) along the path after ``world.resample(path, spacing)``.

    For three consecutive points ``a, b, c`` use the Menger curvature ``4 * area(a, b, c) / (|ab| |bc| |ca|)``
    with a sign: positive for a left turn. Returns an array with one value per interior point
    (empty if fewer than 3 points).
    """
    # BEGIN TODO 5
    p = resample(path, spacing)
    if len(p) < 3:
        return np.zeros(0)
    a, b, c = p[:-2], p[1:-1], p[2:]
    # cross = 2 * signed area of triangle abc (> 0 for a left turn)
    cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    den = (np.linalg.norm(b - a, axis=1) * np.linalg.norm(c - b, axis=1) * np.linalg.norm(c - a, axis=1))
    k = np.zeros(len(cross))
    ok = den > 1e-12
    k[ok] = 2.0 * cross[ok] / den[ok]                  # 4 * area / (|ab||bc||ca|), area = cross / 2
    return k
    # END TODO 5


# ============================================================================ TODO 6 · pure pursuit
def pure_pursuit(pose, path, idx: int, lookahead: float, v_ref: float = 0.6, w_max: float = W_MAX):
    """Pure pursuit for a unicycle.

    1. Move ``idx`` forward (never backward) to the path point closest to the robot, searching only a short
       window ahead (at most ``2 * lookahead`` m of path) so a path that comes back near itself is not skipped.
    2. Target = first path point at least ``lookahead`` m from the robot, searching forward from ``idx``;
       if none is that far, the last point.
    3. ``alpha`` = bearing of the target in the robot frame. If ``|alpha| > pi/2`` turn in place:
       ``v = 0, w = w_max * sign(alpha)``. Otherwise ``w = 2 v_ref sin(alpha) / L`` with ``L`` the distance to the
       target; if ``|w| > w_max`` clip it and lower ``v`` so the turning radius stays the same.

    Args:
        pose: ``(x, y, yaw)``.
        path: ``(N, 2)`` points, densely spaced (use ``world.resample``).

    Returns:
        ``(v, w, idx, target)``.
    """
    # BEGIN TODO 6
    path = np.asarray(path, float)
    xy = np.array([float(pose[0]), float(pose[1])])
    yaw = float(pose[2])
    idx = min(max(int(idx), 0), len(path) - 1)

    # 1. closest point, only forward and only within 2 * lookahead of arc length
    seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path[idx:], axis=0), axis=1))]
    end = idx + int(np.searchsorted(seg, 2.0 * lookahead, side="right"))
    window = path[idx:max(end, idx + 1)]
    idx += int(np.argmin(np.sum((window - xy) ** 2, axis=1)))

    # 2. first point at least `lookahead` away, searching forward
    far = np.flatnonzero(np.linalg.norm(path[idx:] - xy, axis=1) >= lookahead)
    target = path[idx + int(far[0])] if len(far) else path[-1]

    # 3. steering
    dx, dy = target[0] - xy[0], target[1] - xy[1]
    L = math.hypot(dx, dy)
    alpha = float(wrap(math.atan2(dy, dx) - yaw))
    if abs(alpha) > math.pi / 2:                       # target behind: turn in place
        return 0.0, float(w_max * np.sign(alpha)), idx, target.copy()
    if L < 1e-9:
        return 0.0, 0.0, idx, target.copy()
    v = float(v_ref)
    w = 2.0 * v * math.sin(alpha) / L                  # curvature 2 sin(alpha) / L times speed
    if abs(w) > w_max:
        v *= w_max / abs(w)                            # keep R = v / w = L / (2 sin alpha)
        w = math.copysign(w_max, w)
    return v, w, idx, target.copy()
    # END TODO 6


# ============================================================================ TODO 7 · closed loop
def navigate(world, path, lookahead: float = 0.6, v_ref: float = 0.6, max_time: float = 60.0, goal_tol: float = 0.15,
             start_pose=None):
    """Follow ``path`` with ``pure_pursuit`` on the simulated robot until one of:

    * ``"goal"``: the robot centre is within ``goal_tol`` of the last path point,
    * ``"collision"``: ``world.collides(xy)`` after a step (stop there),
    * ``"timeout"``: ``max_time`` seconds elapsed.

    Steps: resample the path every 0.05 m; state ``[x, y, yaw, v, w]`` starts at ``start_pose`` (default
    ``world.start``) at rest; each step call ``pure_pursuit`` then ``unicycle_step`` from ``world.py`` (time step ``DT``).
    Within ``lookahead`` of the goal, scale ``v_ref`` by ``distance / lookahead`` (but at least 0.1 m/s) so the
    robot does not overshoot.

    Returns:
        ``{"status": str, "time": float, "traj": (T+1, 5) array of states including the start}``.
    """
    # BEGIN TODO 7
    ref = resample(path, 0.05)
    goal = ref[-1]
    pose = world.start if start_pose is None else start_pose
    state = np.array([pose[0], pose[1], pose[2], 0.0, 0.0], float)
    traj = [state]
    idx = 0
    n_steps = int(round(max_time / DT))                # integer step count: time = steps * DT exactly
    status = "timeout"
    for _ in range(n_steps):
        d_goal = float(np.linalg.norm(state[:2] - goal))
        if d_goal <= goal_tol:
            status = "goal"
            break
        v_cmd = v_ref if d_goal >= lookahead else max(0.1, v_ref * d_goal / lookahead)
        v, w, idx, _ = pure_pursuit(state[:3], ref, idx, lookahead, v_cmd)
        state = unicycle_step(state, v, w)
        traj.append(state)
        if world.collides(state[:2]):
            status = "collision"
            break
    else:
        if float(np.linalg.norm(state[:2] - goal)) <= goal_tol:
            status = "goal"
    traj = np.array(traj)
    return {"status": status, "time": (len(traj) - 1) * DT, "traj": traj}
    # END TODO 7


# ============================================================================ Bonus · plan on your own map
def navigate_replan(world, lookahead: float = 0.6, v_ref: float = 0.6, res: float = 0.05,
                    inflate: float = ROBOT_RADIUS + 0.05, noise_std: float = 0.0, replan_every: float = 1.0,
                    max_time: float = 90.0, goal_tol: float = 0.15, seed: int = 0, n_beams: int = 180):
    """Drive from ``world.start`` to ``world.goal`` WITHOUT the prior map: the robot starts with an empty grid
    (unknown = free), scans with ``lidar_scan(world, pose, n_beams, noise_std=noise_std, rng=...)``, adds the hits
    with your ``scan_to_grid``, plans with your ``astar`` on the inflated grid and follows with ``pure_pursuit``.
    Every ``replan_every`` seconds it scans again and replans from where it is. If the robot's own cell or the goal
    cell becomes blocked in the inflated grid, clear a disc of ``inflate`` around it before planning.

    Returns:
        ``{"status": "goal"|"collision"|"timeout"|"no_path", "time", "traj", "n_replans", "map_hits": int}``.
    """
    # BEGIN BONUS
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = world.bounds
    spec = GridSpec(x0, y0, res, int(math.ceil((x1 - x0) / res)), int(math.ceil((y1 - y0) / res)))
    goal = np.asarray(world.goal, float)[:2]
    hits = np.zeros(spec.shape, bool)                  # raw LiDAR hits, accumulated over scans
    ii, jj = np.meshgrid(np.arange(spec.nx), np.arange(spec.ny), indexing="ij")
    centres_x, centres_y = x0 + (ii + 0.5) * res, y0 + (jj + 0.5) * res

    def clear_disc(grid, xy):
        grid[(centres_x - xy[0]) ** 2 + (centres_y - xy[1]) ** 2 <= inflate * inflate] = False

    state = np.array([world.start[0], world.start[1], world.start[2], 0.0, 0.0], float)
    traj = [state]
    ref, idx, n_replans = None, 0, 0
    every = max(1, int(round(replan_every / DT)))
    n_steps = int(round(max_time / DT))
    status = "timeout"
    for step in range(n_steps + 1):
        if float(np.linalg.norm(state[:2] - goal)) <= goal_tol:
            status = "goal"
            break
        if step == n_steps:
            break
        if step % every == 0:                          # scan, update the map, replan from here
            ranges, angles = lidar_scan(world, state[:3], n_beams, noise_std=noise_std, rng=rng)
            hits, occ = scan_to_grid(ranges, angles, state[:3], spec, inflate=inflate, occ=hits)
            s_cell, g_cell = spec.to_cell(state[:2]), spec.to_cell(goal)
            if spec.inside(s_cell) and occ[s_cell]:
                clear_disc(occ, state[:2])
            if spec.inside(g_cell) and occ[g_cell]:
                clear_disc(occ, goal)
            cells, _ = astar(occ, s_cell, g_cell)
            n_replans += 1
            if cells is None:
                status = "no_path"
                break
            pts = spec.to_xy(np.array(cells))
            pts[0], pts[-1] = state[:2], goal
            ref, idx = resample(pts, 0.05), 0
        d_goal = float(np.linalg.norm(state[:2] - goal))
        v_cmd = v_ref if d_goal >= lookahead else max(0.1, v_ref * d_goal / lookahead)
        v, w, idx, _ = pure_pursuit(state[:3], ref, idx, lookahead, v_cmd)
        state = unicycle_step(state, v, w)
        traj.append(state)
        if world.collides(state[:2]):
            status = "collision"
            break
    traj = np.array(traj)
    return {"status": status, "time": (len(traj) - 1) * DT, "traj": traj, "n_replans": n_replans,
            "map_hits": int(hits.sum())}
    # END BONUS
