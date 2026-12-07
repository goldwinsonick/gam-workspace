"""Path planning on a voxel grid: from one 3D point to another, around obstacles.

    grid = voxel_grid(points, lo, hi, voxel=0.02, clearance=0.03, inflation_radius=0.15)
    path = plan_path(grid, start, goal)          # (M, 3) world points, or None

In : obstacle points (N, 3), workspace bounds, start and goal (3,), all world, metres.
Out: the path as world points from start to goal (voxel centres in between), or None if there is none.

No MethodOutput, no Frame: the caller picks the obstacles, start and goal (e.g. the scene's depth points
without the goal target, the gripper position, a target's center).

Choices (and their limits):
- Only seen surfaces are obstacles; space hidden behind them is free (one camera cannot see it).
- A costmap like Nav2's: cells holding a point and those within `clearance` are impassable (lethal);
  free cells within `inflation_radius` cost more, falling off with distance (inflation layer), so the path
  keeps away from obstacles when there is room and still squeezes through narrow gaps.
- Cheapest path with 26 neighbours (diagonals too), step cost = distance x the cells' cost: Dijkstra, compiled
  (skimage.graph.MCP_Geometric). About the same time whatever the scene (~50 ms on a 50^3 grid).
- The start and goal cells are always allowed, even when inside an obstacle or its clearance
  (the goal often sits on a table, the start inside the gripper's own points).
- The path is for one point (e.g. the end effector), not the whole arm.
"""
from __future__ import annotations

import dataclasses

import numpy as np
from scipy import ndimage
from skimage.graph import MCP_Geometric


@dataclasses.dataclass
class VoxelGrid:
    """Occupancy and cost on a regular grid. Cell (i, j, k) covers lo + [i, i+1) * voxel, ... in the world."""
    occupied : np.ndarray                 # (X, Y, Z) bool, True = obstacle (or within clearance of one)
    cost     : np.ndarray                 # (X, Y, Z) float, cost of passing through: inf = occupied, 1 = free,
                                          #   more than 1 = near an obstacle (inflation)
    lo       : np.ndarray                 # (3,) world corner of cell (0, 0, 0), metres
    voxel    : float                      # cell size, metres

    def to_index(self, p: np.ndarray) -> tuple[int, int, int] | None:
        """World point (3,) -> its cell (i, j, k); None if outside the grid."""
        idx = np.floor((np.asarray(p, float) - self.lo) / self.voxel).astype(int)
        if np.all(idx >= 0) and np.all(idx < self.occupied.shape):
            return tuple(int(i) for i in idx)
        return None

    def to_world(self, idx) -> np.ndarray:
        """Cell(s) (..., 3) -> world centre(s) (..., 3)."""
        return self.lo + (np.asarray(idx, float) + 0.5) * self.voxel


def voxel_grid(points: np.ndarray, lo, hi, voxel: float = 0.02, clearance: float = 0.03,
               inflation_radius: float = 0.15, cost_scaling: float = 20.0, inflation_weight: float = 10.0) -> VoxelGrid:
    """Mark the cells holding obstacle points, grow them by `clearance`, then add the inflation cost.

    Cost of a free cell at distance d (metres) from the nearest obstacle cell (like Nav2's inflation layer):
        d <= inflation_radius:  1 + inflation_weight * exp(-cost_scaling * (d - clearance))
        farther:                1

    @param points            (N, 3) obstacle points, world, metres. Points outside [lo, hi) are ignored.
    @param lo, hi            (3,) workspace bounds, world, metres.
    @param voxel             cell size, metres.
    @param clearance         metres: every cell within this distance of an obstacle cell is occupied too
                             (impassable), so the path keeps this distance. 0 = no growing.
    @param inflation_radius  metres from an obstacle cell within which free cells cost more. 0 = no inflation.
    @param cost_scaling      1/metres: how fast the extra cost falls with distance. Higher = it falls faster,
                             the path goes nearer obstacles.
    @param inflation_weight  extra cost just outside the clearance (a free cell costs 1). Higher = the path takes
                             longer detours to stay away.
    @return                  the VoxelGrid.
    """
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    shape = tuple(int(n) for n in np.ceil((hi - lo) / voxel))
    hit = np.zeros(shape, bool)

    # 1. Cells holding a point
    idx = np.floor((np.asarray(points, float) - lo) / voxel).astype(int)
    inside = np.all((idx >= 0) & (idx < shape), axis=1)
    hit[tuple(idx[inside].T)] = True

    # 2. Grow by the clearance: a ball of r cells around each occupied cell
    occupied = hit
    r = int(np.ceil(clearance / voxel))
    if r > 0:
        d = np.arange(-r, r + 1)
        ball = (d[:, None, None] ** 2 + d[None, :, None] ** 2 + d[None, None, :] ** 2) <= r * r
        occupied = ndimage.binary_dilation(hit, structure=ball)

    # 3. Inflation: free cells near an obstacle cost more
    cost = np.ones(shape)
    if hit.any() and inflation_radius > 0:
        # Distance of every cell to the nearest cell holding a point, metres
        dist = ndimage.distance_transform_edt(~hit) * voxel
        near = dist <= inflation_radius
        cost[near] = 1.0 + inflation_weight * np.exp(-cost_scaling * np.maximum(dist[near] - clearance, 0.0))
    cost[occupied] = np.inf

    return VoxelGrid(occupied=occupied, cost=cost, lo=lo, voxel=float(voxel))


def plan_path(grid: VoxelGrid, start, goal) -> np.ndarray | None:
    """Cheapest path from start to goal through the grid's costs (Dijkstra, skimage.graph.MCP_Geometric).

    @param grid   the VoxelGrid.
    @param start  (3,) world, metres.
    @param goal   (3,) world, metres.
    @return       (M, 3) world points: start, the centres of the cells in between, goal.
                  None if there is no path. ValueError if start or goal is outside the grid.
    """
    s, g = grid.to_index(start), grid.to_index(goal)
    if s is None or g is None:
        raise ValueError(f"start {start} or goal {goal} is outside the grid")

    # 1. Cost of passing through each cell (the grid's: inf = impassable, more than 1 = near an obstacle)
    costs = grid.cost.copy()
    for c in (s, g):
        if not np.isfinite(costs[c]):
            # Start or goal inside an obstacle or its clearance: allowed anyway
            costs[c] = 1.0

    # 2. Cheapest path: 26 neighbours, a step costs its length (diagonals sqrt(2), sqrt(3)) x the cells' cost
    mcp = MCP_Geometric(costs, fully_connected=True)
    total, _ = mcp.find_costs([s], [g])       # stops once the goal is reached
    if not np.isfinite(total[g]):
        # The goal was not reached: no path
        return None

    # 3. The cells from start to goal, as world points
    cells = mcp.traceback(g)
    middle = grid.to_world(cells[1:-1]).reshape(-1, 3)
    return np.vstack([np.asarray(start, float), middle, np.asarray(goal, float)])
