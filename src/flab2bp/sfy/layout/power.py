"""Power poles for a manifold build, and the wires that put every machine on one.

A row of machines is unpowered until something joins each machine's power
connection to a pole, and the poles to each other.  This module is that stage:
it stands a line of poles along each row and hands back the
:class:`~flab2bp.sfy.layout.model.PoleObj` and
:class:`~flab2bp.sfy.layout.model.WireObj` a placement carries, or refuses with a
named cause.

:func:`place` is the manifold's own stage and the rows are its shape.  What is
not the manifold's -- every number a pole stands on, :class:`Pole`, :func:`wire`
and :func:`hold_to_the_link_count` -- is public so that
:mod:`flab2bp.sfy.layout.grid_power`, which stands the same poles on a lattice
node instead of along a row, reads them here rather than restating them.

Where the numbers come from
---------------------------
Everything about a pole and a wire is read out of ``registry.json``:

* which connection a pole offers and where it sits -- ``PowerConnection``'s
  ``translation``, ``(0, 0, 760)`` on a Mk2, and the machine's own ``PowerInput``
  or ``PowerConnection`` likewise, so a wire's length is measured between the two
  points the game would join;
* how many wires one connection takes -- ``Port.max_connections``, 7 on a Mk2 and
  1 on a machine, each with a ``max_connections_source`` saying which game asset
  it was read from;
* how far a wire reaches -- ``limits.wire_max_cm``, which is
  ``AFGBuildableWire::mMaxLength`` out of Docs.json;
* the grid a pole stands on -- :func:`pole_grid_cm`;
* every clearance box the pole line is placed against.

Three things are **ours**, and each says so where it is made:
:data:`POLE_CLASS` and :data:`WIRE_CLASS` (which of the game's classes this
project builds with), :data:`CHAIN_LINKS_PER_POLE` (how many of a pole's links
are held back for the pole-to-pole chain), and where along the row a pole line
stands -- :func:`_pole_band`, which computes the choice from the boxes rather
than assuming a gap.

Legality is the validator's
---------------------------
Nothing here decides what the game accepts.  ``power.wires`` in
:mod:`flab2bp.sfy.layout.validate` is the judge: it measures every wire against
``wire_max_cm``, counts the links on every connection against
``max_connections``, and walks the wire graph to check that every machine reaches
a pole.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

from flab2bp.sfy.geometry import box_bounds as geometry_box_bounds
from flab2bp.sfy.geometry import quat_rotate, world_port
from flab2bp.sfy.layout.manifold import grid_ceil, grid_floor, hard_footprint_cm
from flab2bp.sfy.layout.model import (
    AttachmentObj,
    BeltRun,
    LiftObj,
    Link,
    MachineObj,
    PoleObj,
    Pose,
    Vector,
    WireObj,
)
from flab2bp.sfy.layout.validate import _belt_chain, attachment_boxes, lift_box
from flab2bp.sfy.registry import ClearanceBox, Port, Registry
from flab2bp.sfy.spec import Designer

__all__ = [
    "CHAIN_LINKS_PER_POLE",
    "POLE_CLASS",
    "WIRE_CLASS",
    "PerMachinePower",
    "Pole",
    "PowerError",
    "PowerPlan",
    "PowerRow",
    "box_bounds",
    "hold_to_the_link_count",
    "machine_budget",
    "place",
    "pole_grid_cm",
    "power_port",
    "wire",
    "wire_limit_cm",
]

POLE_CLASS = "Build_PowerPoleMk2_C"
"""Which pole this project builds with.  **Ours**: the registry offers three
free-standing marks and a wall socket, and nothing in the game says which one a
build should use.  The Mk2 is chosen because its ``PowerConnection`` takes seven
wires where the Mk1's takes four, so one pole covers five machines instead of
two, and because the fixture corpus carries a template of it (the Mk3's is not in
any fixture, so it cannot be stamped out)."""

WIRE_CLASS = "Build_PowerLine_C"
"""Which wire this project builds with.  **Ours** in the same narrow sense: the
registry gives a ``wire_max_cm`` to exactly two classes, and the other is
``Build_XmassLightsLine_C``, a decoration."""

CHAIN_LINKS_PER_POLE = 2
"""How many of a pole's links are held back for the pole-to-pole chain.

**Ours.**  A pole in the middle of a line spends one link on each neighbour; a
pole at the end of a row spends one inside the row and one on the row beside it.
Two is therefore the most any pole in this build form spends on the chain, and
holding two back on every pole makes the machine budget the same number for all
of them -- five on a Mk2 -- rather than a figure that depends on where in the
line the pole happens to land.
"""

_EPS = 1e-6


class PowerError(ValueError):
    """Power this module will not lay, with the cause the strategy names.

    ``cause`` is a discriminator rather than prose, and there are five:

    * ``"wire"`` -- no pole line this module will stand puts a machine inside
      ``wire_max_cm``;
    * ``"room"`` -- nowhere in the designer holds a pole whose box meets no hard
      box, or a row with nothing in it to stand one against;
    * ``"port"`` -- a class the build uses has no power connection to wire, or
      more than one;
    * ``"data"`` -- the registry has no buildable of a class this stage was asked
      about, which is a hole in the extraction rather than a fact about the
      build;
    * ``"limits"`` -- the registry states no bound this stage needs: the hologram
      grid a pole snaps to, or a wire class's own maximum length.

    :mod:`flab2bp.sfy.layout.strategy` turns each into the refusal a caller sees,
    so the refusal strings live in one place.
    """

    def __init__(self, cause: str, detail: str) -> None:
        super().__init__(detail)
        self.cause = cause
        self.detail = detail


@dataclass(frozen=True, slots=True)
class PowerRow:
    """Machines to wire and the row obstacles their poles must clear."""

    machines: tuple[MachineObj, ...]
    attachments: tuple[AttachmentObj, ...] = ()
    belts: tuple[BeltRun, ...] = ()
    lifts: tuple[LiftObj, ...] = ()


@dataclass(frozen=True, slots=True)
class PerMachinePower:
    """One pole for each machine. Connect each pair and chain the poles by default.

    Look from the input toward the output. Rear means the input face, left
    means the viewer's left. A callback receives the placed machine and its
    world-space power socket in cm, and returns the pole's floor pose.
    """

    position: (
        Literal["rear-left", "rear-right", "front-left", "front-right"]
        | Callable[[MachineObj, Vector], Pose]
    ) = "rear-left"
    connect: bool = True

    def __post_init__(self) -> None:
        if not callable(self.position) and self.position not in (
            "rear-left",
            "rear-right",
            "front-left",
            "front-right",
        ):
            raise ValueError(f"unknown pole position: {self.position!r}")
        if not isinstance(self.connect, bool):
            raise ValueError("connect must be a boolean")

    def pair_gap_cm(self, registry: Registry, pole_class: str) -> float:
        """Space for a corner pole between directly coupled production lines.

        A callback supplies arbitrary positions, so its author chooses the gap.
        """
        if callable(self.position):
            return 0.0
        radius = _base_radius(registry, pole_class)
        return grid_ceil(radius, pole_grid_cm(registry, pole_class)) + radius

    def pose_for(
        self, machine: MachineObj, socket: Vector, registry: Registry, *, radius: float, grid: float
    ) -> Pose:
        """Stay inside this machine's lane and just beyond its input or output face."""
        if callable(self.position):
            return self.position(machine, socket)
        # Local +X is left when facing into a manufacturer's -Y input.
        x0, y0, x1, y1 = hard_footprint_cm(registry.buildables[machine.class_name])
        face, side = self.position.split("-")
        x = grid_floor(x1 - radius, grid) if side == "left" else grid_ceil(x0 + radius, grid)
        y = grid_floor(y0 - radius, grid) if face == "rear" else grid_ceil(y1 + radius, grid)
        origin = machine.pose
        dx, dy, _ = quat_rotate(origin.transform().rotation, (x, y, 0.0))
        return Pose(origin.x + dx, origin.y + dy, origin.z, 0)


@dataclass(frozen=True, slots=True)
class PowerPlan:
    """What this stage adds to a placement, and what it did.

    ``lines`` is one sentence per row for the build's description: where the
    pole line stands and why, since that is a choice of ours rather than a
    number out of the game.
    """

    poles: tuple[PoleObj, ...]
    wires: tuple[WireObj, ...]
    lines: tuple[str, ...]


# --- the numbers a pole stands on ------------------------------------------


def power_port(registry: Registry, class_name: str) -> Port:
    """The one connection this class takes power through.

    ``kind`` is the registry's own classification of a connection component, so
    a machine's ``PowerInput`` and a pole's ``PowerConnection`` are found by what
    they are rather than by what they are called -- the corpus spells the same
    component five different ways.
    """
    buildable = registry.buildables.get(class_name)
    if buildable is None:
        raise PowerError("data", f"the registry has no buildable called {class_name}")
    ports = [port for port in buildable.ports if port.kind == "power"]
    if len(ports) != 1:
        raise PowerError(
            "port",
            f"{class_name} has {len(ports)} power connections in the registry, and this "
            "module wires exactly one",
        )
    return ports[0]


def pole_grid_cm(registry: Registry, class_name: str) -> float:
    """The grid a pole of this class snaps to, in centimetres.

    ``Buildable.grid_snap_cm`` is filled where the class's hologram overrides
    ``AFGBuildableHologram::mGridSnapSize``; in the shipped assets that is
    ``Holo_PowerPole_C`` (all three power pole marks, the Power Tower and its
    platform) and ``Holo_StreetLight_C``, every one of them at 50.
    :data:`POLE_CLASS` is one of them: the Mk2 restates no ``mHologramClass`` of
    its own, which in a cooked asset means the archetype's -- the Mk1's
    ``Holo_PowerPole_C`` -- and the extractor reads it through the class's
    supers.  A class no hologram in that chain gives a grid snaps on the global
    one instead, which is ``limits.hologram_grid_cm``: 100, read out of the
    shipped DLL.

    Taking the global grid where the chain is silent is the safe reading in both
    directions, and ``buildable.grid_snap`` is why.  That rule's effect is
    ``snap``, not ``refuse``: ``SnapToFloor`` loads ``mGridSnapSize`` and passes
    it to ``FHologramHelpers::SnapToFloor``, which MOVES the hologram, and nothing
    in it turns a placement away for standing off the grid.  So being on the
    wrong grid would cost a nudge rather than a build -- and 100 is a multiple of
    50, so a pole placed on the global grid stands on the 50 cm one as well.
    """
    buildable = registry.buildables.get(class_name)
    if buildable is None:
        raise PowerError("data", f"the registry has no buildable called {class_name}")
    if buildable.grid_snap_cm is not None:
        return buildable.grid_snap_cm
    grid = registry.limits.hologram_grid_cm
    if grid is None:
        raise PowerError("limits", "the registry states no hologram grid, so a pole has no grid")
    return grid


def wire_limit_cm(registry: Registry, class_name: str) -> float:
    """How far one wire of this class reaches, from ``limits.wire_max_cm``."""
    limit = registry.limits.wire_max_cm.get(class_name)
    if limit is None:
        raise PowerError("limits", f"the registry gives {class_name} no maximum wire length")
    return limit


def machine_budget(registry: Registry, class_name: str) -> int:
    """How many machines one pole of this class may carry.

    Its connection's ``max_connections`` less :data:`CHAIN_LINKS_PER_POLE`.
    """
    port = power_port(registry, class_name)
    if port.max_connections is None:
        raise PowerError("data", f"{class_name}'s {port.name} has no link count in the registry")
    budget = port.max_connections - CHAIN_LINKS_PER_POLE
    if budget < 1:
        raise PowerError(
            "port",
            f"{class_name}'s {port.name} takes {port.max_connections} wires, which the "
            f"pole chain alone spends",
        )
    return budget


# --- clearance boxes, where they stand -------------------------------------


def box_bounds(box: ClearanceBox, pose: Pose) -> tuple[Vector, Vector]:
    """An axis-aligned ``(min, max)`` around one clearance box on an object.

    :func:`flab2bp.sfy.geometry.box_bounds` does the arithmetic -- the same
    composition the validator places a box with and the row builder measures a
    band with -- and this takes the :class:`~flab2bp.sfy.layout.model.Pose` a
    placed object carries rather than its transform.
    """
    return geometry_box_bounds(box, pose.transform())


def _laps(a: tuple[Vector, Vector], b: tuple[Vector, Vector]) -> bool:
    return all(a[1][i] > b[0][i] + _EPS and a[0][i] < b[1][i] - _EPS for i in range(3))


def _boxes(
    registry: Registry, class_name: str, pose: Pose, *, soft: bool
) -> list[tuple[Vector, Vector]]:
    buildable = registry.buildables.get(class_name)
    if buildable is None:
        return []
    return [box_bounds(box, pose) for box in buildable.clearance if box.soft is soft]


# --- where a pole line stands ----------------------------------------------


def _pole_band(
    row: PowerRow, registry: Registry, grid: float, depth: float, designer: Designer
) -> list[tuple[float, str]]:
    """Every ``Y`` a pole line may stand at in this row, best first.

    **Ours**, and computed rather than assumed.  The brief's first choice is the
    gap between the machine line and the merger chain, so the band from the
    machines' own hard ``+Y`` face to the chain's near face is tried first, and
    only where that band is narrower than the pole's own box does the line go
    past the chain instead.  Which of the two happened is reported, because it
    is a choice and not a measurement.
    """
    line_y = max(machine.pose.y for machine in row.machines)
    machine_face = max(
        high[1]
        for machine in row.machines
        for _, high in _boxes(registry, machine.class_name, machine.pose, soft=False)
    )
    chain = [
        bounds
        for attachment in row.attachments
        if attachment.pose.y > line_y
        for bounds in (
            *_boxes(registry, attachment.class_name, attachment.pose, soft=False),
            *_boxes(registry, attachment.class_name, attachment.pose, soft=True),
        )
    ]
    wall = designer.half_cm - depth / 2.0
    out: list[tuple[float, str]] = []
    if chain:
        near = min(low[1] for low, _ in chain)
        far = max(high[1] for _, high in chain)
        first = grid_ceil(machine_face + depth / 2.0, grid)
        out += [
            (y, "between the machine line and the merger chain")
            for y in _steps(first, min(near - depth / 2.0, wall), grid)
        ]
        out += [
            (y, "beyond the merger chain")
            for y in _steps(grid_ceil(far + depth / 2.0, grid), wall, grid)
        ]
    else:
        out += [
            (y, "past the machine line")
            for y in _steps(grid_ceil(machine_face + depth / 2.0, grid), wall, grid)
        ]
    return out


def _steps(first: float, last: float, grid: float) -> list[float]:
    out = []
    y = first
    while y <= last + _EPS:
        out.append(y)
        y += grid
    return out


def _pole_xs(
    row: PowerRow, count: int, registry: Registry, grid: float, designer: Designer, width: float
) -> list[float]:
    """Where ``count`` poles stand along the row, one per group of machines.

    **Ours**: the candidates are the midpoints of the machine pitch -- between
    each pair of neighbours, and half a pitch outside each end -- and each group
    of machines takes the free candidate nearest its own centre.  A midpoint is
    the one place along a row that is never inside a machine.

    The two END candidates stand half a pitch OUTSIDE the machine line, so a row
    whose machines reach the designer wall would put one outside it and
    ``geom.bounds`` would refuse the build.  They are clamped to the designer the
    same way :func:`_pole_band` clamps the band across ``Y``: a candidate whose
    own box would leave the floor is dropped, and a row with nowhere left to
    stand a pole refuses rather than standing one outside.

    The clamp is applied to the SNAPPED candidate, because where a pole stands is
    the grid value and not the midpoint that suggested it.
    """
    machines = sorted(row.machines, key=lambda m: m.pose.x)
    if not machines:
        raise PowerError("room", "a row with no machines in it has nowhere to stand a pole")
    xs = [machine.pose.x for machine in machines]
    if len(xs) > 1:
        pitch = min(b - a for a, b in itertools.pairwise(xs))
        mids = [(a + b) / 2.0 for a, b in itertools.pairwise(xs)]
    else:
        low, _ = _boxes(registry, machines[0].class_name, machines[0].pose, soft=False)[0]
        pitch = 2.0 * (xs[0] - low[0])
        mids = []
    wall = designer.half_cm - width / 2.0
    # SNAPPED first, then measured against the wall: a pole stands on the grid,
    # so the candidate that matters is the one it will really stand at.  Filtering
    # the un-snapped value and rounding afterwards puts a pole back outside the
    # floor -- half a grid step is 50 cm and a box corner does not forgive it.
    candidates = [
        x
        for x in (
            _grid_round(value, grid) for value in (xs[0] - pitch / 2.0, *mids, xs[-1] + pitch / 2.0)
        )
        if abs(x) <= wall + _EPS
    ]
    if not candidates:
        raise PowerError(
            "room",
            f"every place a pole could stand along this row is outside the "
            f"{designer.mark} designer, whose floor ends at x = {wall:.0f}",
        )
    taken: set[int] = set()
    out: list[float] = []
    for group in _groups(machines, count):
        centre = (group[0].pose.x + group[-1].pose.x) / 2.0
        pick = min(
            (i for i in range(len(candidates)) if i not in taken),
            key=lambda i: (abs(candidates[i] - centre), candidates[i]),
            default=None,
        )
        if pick is None:
            raise PowerError(
                "room",
                f"a row of {len(machines)} machines has no {count} midpoints to stand poles at",
            )
        taken.add(pick)
        out.append(candidates[pick])
    if len(set(out)) != len(out):
        raise PowerError("room", f"two poles in one row snap to the same x on a {grid:.0f} cm grid")
    return sorted(out)


def _groups(machines: Sequence[MachineObj], count: int) -> list[tuple[MachineObj, ...]]:
    """``count`` runs of neighbouring machines, as even as the count allows."""
    base, extra = divmod(len(machines), count)
    out: list[tuple[MachineObj, ...]] = []
    at = 0
    for index in range(count):
        size = base + (1 if index < extra else 0)
        out.append(tuple(machines[at : at + size]))
        at += size
    return out


def _grid_round(value: float, grid: float) -> float:
    return round(value / grid) * grid


def _stand(
    row: PowerRow,
    count: int,
    registry: Registry,
    grid: float,
    designer: Designer,
    pole_class: str = POLE_CLASS,
) -> tuple[list[Pose], str]:
    """``count`` pole poses along this row, and which band they stand in."""
    pole = registry.buildables[pole_class]
    origin = Pose(0.0, 0.0, 0.0, 0.0)
    spans = [box_bounds(box, origin) for box in pole.clearance]
    depth = max((high[1] - low[1] for low, high in spans), default=0.0)
    width = max((high[0] - low[0] for low, high in spans), default=0.0)
    if not row.machines:
        raise PowerError("room", "a row with no machines in it has nowhere to stand a pole")
    z = min(machine.pose.z for machine in row.machines)
    xs = _pole_xs(row, count, registry, grid, designer, width)
    standing: list[MachineObj | AttachmentObj] = [*row.machines, *row.attachments]
    hard = [
        bounds
        for obj in standing
        for bounds in _boxes(registry, obj.class_name, obj.pose, soft=False)
    ]
    for y, where in _pole_band(row, registry, grid, depth, designer):
        poses = [Pose(x, y, z, 0.0) for x in xs]
        if all(
            not _laps(box_bounds(box, pose), other)
            for pose in poses
            for box in pole.clearance
            for other in hard
        ):
            return poses, where
    raise PowerError(
        "room",
        f"no y in this row holds a {pole_class} whose box meets no hard box",
    )


# --- wiring -----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Pole:
    """One pole before it has an id: where it stands, and which row it serves.

    Public so that a second placer can hand its own poles to :func:`wire` rather
    than writing the wire-length refusal out again.  A build with no rows in it
    -- the grid-routed one -- puts every pole in row ``0``, which costs it
    nothing: ``row`` only groups a chain, and one group is what it wants.
    """

    row: int
    pose: Pose
    where: Vector


def _port_at(pose: Pose, port: Port) -> Vector:
    return world_port(pose.transform(), port)


def _plan_wires(
    rows: Sequence[PowerRow],
    poles: Sequence[Pole],
    registry: Registry,
    *,
    limit: float,
    capacity: int,
) -> tuple[list[tuple[int, MachineObj]], int | None]:
    """Each machine's pole, or the row whose machine no pole reaches.

    A machine takes the nearest pole that still has a link free, measured
    between the two connection points -- the pole's ``PowerConnection`` on its
    own transform and the machine's power port on its -- which is the distance
    ``power.wires`` will measure.
    """
    left = [capacity] * len(poles)
    chosen: list[tuple[int, MachineObj]] = []
    for index, row in enumerate(rows):
        for machine in row.machines:
            at = _port_at(machine.pose, power_port(registry, machine.class_name))
            order = sorted(
                (i for i in range(len(poles)) if left[i] > 0),
                key=lambda i: (math.dist(at, poles[i].where), i),
            )
            if not order:
                raise PowerError("wire", "the pole line has no link left for a machine")
            pick = order[0]
            if math.dist(at, poles[pick].where) > limit:
                return chosen, index
            left[pick] -= 1
            chosen.append((pick, machine))
    return chosen, None


def _base_radius(registry: Registry, pole_class: str) -> float:
    """Conservative half-width of a freestanding pole on either horizontal axis."""
    pole = registry.buildables.get(pole_class)
    if pole is None or not pole.clearance:
        raise PowerError("data", f"{pole_class} has no clearance box in the registry")
    origin = Pose(0, 0, 0, 0)
    return max(
        abs(bound[i]) for box in pole.clearance for bound in box_bounds(box, origin) for i in (0, 1)
    )


def _dedicated_poles(
    rows: Sequence[PowerRow],
    registry: Registry,
    designer: Designer,
    policy: PerMachinePower,
    pole_class: str,
    grid: float,
    limit: float,
) -> list[Pole]:
    """Check each requested pose before committing any object ids."""
    port = power_port(registry, pole_class)
    boxes = registry.buildables[pole_class].clearance
    radius = _base_radius(registry, pole_class)
    occupied = [
        bounds
        for row in rows
        for m in row.machines
        for bounds in _boxes(registry, m.class_name, m.pose, soft=False)
    ]
    bodies = [
        body for row in rows for obj in row.attachments for body in attachment_boxes(obj, registry)
    ]
    bodies.extend(box for row in rows for belt in row.belts for box in _belt_chain(belt))
    bodies.extend(lift_box(lift, registry) for row in rows for lift in row.lifts)
    poles: list[Pole] = []
    for index, row in enumerate(rows):
        for m in row.machines:
            socket = _port_at(m.pose, power_port(registry, m.class_name))
            pose = policy.pose_for(m, socket, registry, radius=radius, grid=grid)
            where = _port_at(pose, port)
            if policy.connect and math.dist(socket, where) > limit:
                raise PowerError("wire", f"machine {m.id} cannot reach its assigned pole")
            for box in boxes:
                low, high = box_bounds(box, pose)
                if (
                    min(low[:2]) < -designer.half_cm
                    or max(high[:2]) > designer.half_cm
                    or low[2] < 0
                    or high[2] > designer.height_cm
                ):
                    raise PowerError("room", f"pole for machine {m.id} leaves the designer")
                if any(_laps((low, high), other) for other in occupied) or any(
                    all(
                        low[k] < b.centre[k] + b.reach[k] - _EPS
                        and high[k] > b.centre[k] - b.reach[k] + _EPS
                        for k in range(3)
                    )
                    for b in bodies
                ):
                    raise PowerError("room", f"pole for machine {m.id} overlaps the layout")
            occupied.extend(box_bounds(box, pose) for box in boxes)
            poles.append(Pole(index, pose, where))
    return poles


def place(
    rows: Sequence[PowerRow],
    registry: Registry,
    *,
    ids: Iterator[int],
    designer: Designer,
    pole_class: str = POLE_CLASS,
    wire_class: str = WIRE_CLASS,
    power_policy: PerMachinePower | None = None,
) -> PowerPlan:
    """Stand a pole line along every row and wire the build onto it.

    A per-machine policy pins the pairing instead of using nearest-pole assignment.
    Otherwise, one pole per ``ceil(machines / machine_budget)`` to start with, and one more
    whenever a machine's nearest free pole is past ``wire_max_cm``.  The poles
    are chained along each row and row to row, so the whole build is one circuit
    -- which is what ``power.wires`` walks.
    """
    if not rows or not any(row.machines for row in rows):
        return PowerPlan((), (), ())
    if pole_class not in ("Build_PowerPoleMk1_C", POLE_CLASS, "Build_PowerPoleMk3_C"):
        raise PowerError("port", f"expected a Mk.1–3 power pole, got {pole_class}")
    grid = pole_grid_cm(registry, pole_class)
    limit = wire_limit_cm(registry, wire_class)
    budget = machine_budget(registry, pole_class)
    pole_port = power_port(registry, pole_class)
    if power_policy is not None:
        poles = _dedicated_poles(rows, registry, designer, power_policy, pole_class, grid, limit)
        chosen = list(enumerate(machine for row in rows for machine in row.machines))
        lines: tuple[str, ...] = (f"one {pole_class} per machine",)
    else:
        counts = [max(1, -(-len(row.machines) // budget)) for row in rows]
        while True:
            poles = []
            wheres: list[str] = []
            for index, row in enumerate(rows):
                poses, where = _stand(row, counts[index], registry, grid, designer, pole_class)
                wheres.append(where)
                poles += [Pole(index, pose, _port_at(pose, pole_port)) for pose in poses]
            chosen, short = _plan_wires(rows, poles, registry, limit=limit, capacity=budget)
            if short is None:
                break
            counts[short] += 1
            if counts[short] > len(rows[short].machines):
                raise PowerError(
                    "wire",
                    f"row {short} cannot be reached by a {wire_class}: even one pole per machine "
                    f"leaves a machine further than {limit:.0f} cm from its pole",
                )
        lines = tuple(
            f"row {index}: {counts[index]} x {pole_class} at y="
            f"{next(p.pose.y for p in poles if p.row == index):.0f}, {where}"
            for index, where in enumerate(wheres)
        )
    placed = [PoleObj(next(ids), pole_class, pole.pose) for pole in poles]
    if power_policy is not None and not power_policy.connect:
        return PowerPlan(tuple(placed), (), lines)
    wires = _chain(
        poles,
        placed,
        ids=ids,
        wire_class=wire_class,
        limit=limit,
        port=pole_port,
        join_nearest_ends=power_policy is not None and len(rows) == 2,
    )
    classes = {pole.id: pole.class_name for pole in placed}
    for pick, machine in chosen:
        classes[machine.id] = machine.class_name
        wires.append(
            WireObj(
                next(ids),
                wire_class,
                Link(
                    (placed[pick].id, pole_port.name),
                    (machine.id, power_port(registry, machine.class_name).name),
                ),
            )
        )
    hold_to_the_link_count(wires, registry, classes)
    return PowerPlan(tuple(placed), tuple(wires), lines)


def _chain(
    poles: Sequence[Pole],
    placed: Sequence[PoleObj],
    *,
    ids: Iterator[int],
    wire_class: str,
    limit: float,
    port: Port,
    join_nearest_ends: bool = False,
) -> list[WireObj]:
    """Chain each row, then join consecutive rows at their endpoints.

    The row-to-row wire is what makes the build ONE circuit rather than one per
    row, which is what ``power.wires``' walk asks for.  A wire past the limit is
    refused rather than shortened with an extra pole in the corridor margin: no
    two points inside the largest Blueprint Designer are 6800 cm apart and a
    power line reaches 10000, so a chain wire that is too long means the numbers
    have moved, not that the build needs a relay.
    """
    out: list[WireObj] = []
    by_row: dict[int, list[int]] = {}
    for index, pole in enumerate(poles):
        by_row.setdefault(pole.row, []).append(index)
    ends: list[tuple[int, int]] = []
    for row in sorted(by_row):
        line = sorted(by_row[row], key=lambda i: poles[i].pose.x)
        ends.append((line[0], line[-1]))
        out += [
            wire(poles, placed, a, b, ids, wire_class, limit, port)
            for a, b in itertools.pairwise(line)
        ]
    for previous, following in itertools.pairwise(ends):
        last, first = previous[1], following[0]
        if join_nearest_ends:
            # Opposing rows have reversed corner offsets. Use the shortest
            # cross-aisle link while preserving the chain's two-link budget.
            last, first = min(
                itertools.product(previous, following),
                key=lambda pair: math.dist(poles[pair[0]].where, poles[pair[1]].where),
            )
        out.append(wire(poles, placed, last, first, ids, wire_class, limit, port))
    return out


def wire(
    poles: Sequence[Pole],
    placed: Sequence[PoleObj],
    a: int,
    b: int,
    ids: Iterator[int],
    wire_class: str,
    limit: float,
    port: Port,
) -> WireObj:
    span = math.dist(poles[a].where, poles[b].where)
    if span > limit:
        raise PowerError(
            "wire",
            f"the pole chain wants a wire of {span:.0f} cm and a {wire_class} reaches "
            f"{limit:.0f} cm",
        )
    return WireObj(
        next(ids), wire_class, Link((placed[a].id, port.name), (placed[b].id, port.name))
    )


def hold_to_the_link_count(
    wires: Sequence[WireObj], registry: Registry, classes: dict[int, str]
) -> None:
    """Refuse a connection this module has overloaded, before the validator sees it.

    ``power.wires`` would report the same thing; refusing here means the module
    never hands back a placement it already knows the validator will fail.
    """
    counts: dict[tuple[int, str], int] = {}
    for wire in wires:
        for side in (wire.link.a, wire.link.b):
            counts[side] = counts.get(side, 0) + 1
    for side, count in counts.items():
        allowed = power_port(registry, classes[side[0]]).max_connections
        if allowed is not None and count > allowed:
            raise PowerError(
                "port",
                f"object {side[0]}'s {side[1]} would carry {count} wires, past the {allowed} "
                "the registry says it takes",
            )
