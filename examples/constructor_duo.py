"""A right-fed Constructor row and 2x2 section for placement on an existing floor."""

from collections.abc import Iterator
from dataclasses import replace
from itertools import count
from math import inf

from flab2bp.lab.data import load_vendored
from flab2bp.lab.url import Game
from flab2bp.sfy.codec import write_sbp
from flab2bp.sfy.header import BlueprintRecord, write_record
from flab2bp.sfy.layout.emit import emit
from flab2bp.sfy.layout.floor import foundations
from flab2bp.sfy.layout.manifold import UnconfiguredRow, build_row
from flab2bp.sfy.layout.model import SfyPlacement
from flab2bp.sfy.layout.power import PerMachinePower
from flab2bp.sfy.layout.validate import validate
from flab2bp.sfy.pipeline import lab_map, newest_fixture_header, registry, template_library
from flab2bp.sfy.sections import build_section
from flab2bp.sfy.sections.model import transform_placement
from flab2bp.sfy.spec import designer
from flab2bp.spec import BeltTier

REAR_LEFT = PerMachinePower(position="rear-left", connect=True)


def _belts() -> list[BeltTier]:
    belt = "conveyor-belt-mk1"
    speed = load_vendored(Game.SFY).belt_speed(belt)
    return [BeltTier(item_id=belt, items_per_second=speed)]


def constructor_duo(
    *,
    power_policy: PerMachinePower = REAR_LEFT,
    belt_gap_cm: float = 90,
) -> SfyPlacement:
    """Looking at the inputs, feed from the right and collect on the left."""
    data = registry()
    frame = designer("mk1", data)
    ids = count(1)
    row = build_row(
        UnconfiguredRow("Build_ConstructorMk1_C", 2),
        data,
        designer=frame,
        belt_tiers=_belts(),
        machine_gap_cm=0,
        belt_gap_cm=belt_gap_cm,
        pole_class="Build_PowerPoleMk1_C",
        power_policy=power_policy,
        next_id=ids,
    )
    return _right_fed(row.placement(frame), ids)


def constructor_2x2(
    *,
    power_policy: PerMachinePower = REAR_LEFT,
    belt_gap_cm: float = 90,
) -> SfyPlacement:
    """Two opposing pairs. Each middle splitter supplies both sides of one column."""
    data = registry()
    ids = count(1)
    section = build_section(
        UnconfiguredRow("Build_ConstructorMk1_C", 4),
        designer("mk2", data),
        data,
        lab_map(),
        belt_tiers=_belts(),
        ids=ids,
        deadline=inf,
        row_count=2,
        machine_gap_cm=0,
        belt_gap_cm=belt_gap_cm,
        collector_turn="splitter",
        reserve_bend_space=True,
        pole_class="Build_PowerPoleMk1_C",
        power_policy=power_policy,
    )
    return _right_fed(section.placement, ids)


def _right_fed(layout: SfyPlacement, ids: Iterator[int]) -> SfyPlacement:
    # Centre the two machine columns over the floor, then turn the whole network.
    data = registry()
    frame = layout.designer
    x = sum(m.pose.x for m in layout.machines) / len(layout.machines)
    placed = transform_placement(layout, (x, 0, 0), 180)
    # Validate with a supporting floor. The player's foundations supply it at placement.
    supported = replace(placed, foundations=foundations(frame, data, ids))
    report = validate(supported, None, data, library=template_library())
    if report.errors:
        raise ValueError([error.message for error in report.errors])
    return transform_placement(placed, (0, 0, -placed.machines[0].pose.z))


def blueprint_pair(placement: SfyPlacement) -> tuple[bytes, bytes]:
    """Return the .sbp and .sbpcfg bytes in that order."""
    header = newest_fixture_header()
    blueprint = emit(
        placement,
        registry(),
        template_library(),
        lab_map(),
        build_version=header.build_version,
        version_data=header.version_data,
    )
    count_text = {2: "Two", 4: "Four"}[len(placement.machines)]
    record = BlueprintRecord.new(
        f"{count_text} Constructors. Feed the right splitter and collect from the left merger. "
        "Choose recipes and supply power after placement."
    )
    return write_sbp(blueprint), write_record(record)
