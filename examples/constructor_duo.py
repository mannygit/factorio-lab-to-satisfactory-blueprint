"""A right-fed, recipe-free Constructor pair for placement on an existing floor."""

from dataclasses import replace
from itertools import count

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
from flab2bp.sfy.sections.model import transform_placement
from flab2bp.sfy.spec import designer
from flab2bp.spec import BeltTier

REAR_LEFT = PerMachinePower(position="rear-left", connect=True)


def constructor_duo(
    *,
    power_policy: PerMachinePower = REAR_LEFT,
    belt_gap_cm: float = 90,
) -> SfyPlacement:
    """Looking at the inputs, feed from the right and collect on the left."""
    data = registry()
    frame = designer("mk1", data)
    belt = "conveyor-belt-mk1"
    speed = load_vendored(Game.SFY).belt_speed(belt)
    ids = count(1)
    row = build_row(
        UnconfiguredRow("Build_ConstructorMk1_C", 2),
        data,
        designer=frame,
        belt_tiers=[BeltTier(item_id=belt, items_per_second=speed)],
        machine_gap_cm=0,
        belt_gap_cm=belt_gap_cm,
        pole_class="Build_PowerPoleMk1_C",
        power_policy=power_policy,
        next_id=ids,
    )
    # Turn the complete network, including the wires and both manifolds.
    placed = transform_placement(row.placement(frame), (row.pitch_cm / 2, 0, 0), 180)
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
    record = BlueprintRecord.new(
        "Two Constructors. Feed the right splitter and collect from the left merger. "
        "Choose recipes and supply power after placement."
    )
    return write_sbp(blueprint), write_record(record)
