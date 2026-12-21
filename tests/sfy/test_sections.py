"""Rates and separated ingredient networks of complete production sections."""

from collections import Counter, defaultdict
from dataclasses import replace
from fractions import Fraction
from itertools import count
from math import inf

import pytest

from flab2bp.sfy.labmap import LabMap, load_lab_map
from flab2bp.sfy.layout.floor import foundations
from flab2bp.sfy.layout.manifold import MERGER_CLASS, SPLITTER_CLASS, UnconfiguredRow
from flab2bp.sfy.layout.model import AttachmentObj, BeltRun
from flab2bp.sfy.layout.power import PerMachinePower
from flab2bp.sfy.layout.validate import attachment_boxes, validate
from flab2bp.sfy.pipeline import template_library
from flab2bp.sfy.registry import Registry, load_registry
from flab2bp.sfy.sections.construction import build_section
from flab2bp.sfy.sections.model import ProductionSection, SectionError, endpoint
from flab2bp.sfy.spec import Designer, SfyMachineGroup, designer
from flab2bp.spec import BeltTier

type Resources = tuple[Registry, LabMap, Designer]


@pytest.fixture(scope="module")
def resources() -> Resources:
    registry = load_registry()
    return registry, load_lab_map(), designer("mk3", registry)


def group(
    machine: str,
    recipe: str,
    machines: int,
    inputs: dict[str, Fraction],
    outputs: dict[str, Fraction],
    last_clock: Fraction = Fraction(1),
) -> SfyMachineGroup:
    return SfyMachineGroup(
        recipe_id=recipe,
        recipe_class=recipe,
        machine_item_id="machine",
        machine_class=machine,
        count=machines,
        clock=Fraction(1),
        last_clock=last_clock,
        max_clock=Fraction(5, 2),
        somersloops=0,
        power_shards_per_machine=0,
        last_power_shards=0,
        inputs_per_machine=inputs,
        outputs_per_machine=outputs,
        power_mw_per_machine=0,
        last_power_mw=0,
    )


def build(
    group_: SfyMachineGroup, resources: Resources, capacity: Fraction = Fraction(20)
) -> ProductionSection:
    registry, lab_map, box = resources
    return build_section(
        group_,
        box,
        registry,
        lab_map,
        belt_tiers=(BeltTier(item_id="conveyor-belt-mk6", items_per_second=capacity),),
        ids=count(1),
        deadline=inf,
    )


def test_odd_opposing_rows_preserve_last_machine_and_collected_rate(resources: Resources) -> None:
    requested = group(
        "Build_ConstructorMk1_C",
        "Recipe_IronRod_C",
        5,
        {"iron-ingot": Fraction(1, 4)},
        {"iron-rod": Fraction(1, 4)},
        last_clock=Fraction(1, 3),
    )
    section = build(requested, resources)
    clocks = Counter(machine.clock for machine in section.placement.machines)
    assert clocks == {Fraction(1): 4, Fraction(1, 3): 1}
    assert sorted(
        Counter(machine.pose.yaw_deg for machine in section.placement.machines).values()
    ) == [2, 3]
    assert [(port.item_id, port.items_per_second) for port in section.inputs] == [
        ("iron-ingot", Fraction(13, 12))
    ]
    assert [(port.item_id, port.items_per_second) for port in section.outputs] == [
        ("iron-rod", Fraction(13, 12))
    ]
    # Every machine port is supplied/drained at that machine's exact clock.
    neighbours: defaultdict[int, list[int]] = defaultdict(list)
    for link in section.placement.links:
        neighbours[link.a[0]].append(link.b[0])
        neighbours[link.b[0]].append(link.a[0])
    for machine in section.placement.machines:
        rates = [
            obj.items_per_second
            for n in neighbours[machine.id]
            if isinstance(obj := section.placement.by_id(n), BeltRun)
        ]
        assert rates == [machine.clock / 4, machine.clock / 4]


def test_single_row_export_does_not_add_one_in_one_out_turn_attachments(
    resources: Resources,
) -> None:
    requested = group(
        "Build_ConstructorMk1_C",
        "Recipe_IronRod_C",
        1,
        {"iron-ingot": Fraction(1, 4)},
        {"iron-rod": Fraction(1, 4)},
    )
    section = build(requested, resources)
    output = section.outputs[0]
    collector = section.placement.by_id(output.object_id)
    assert isinstance(collector, AttachmentObj)
    machine = section.placement.machines[0]
    assert collector.pose.x == machine.pose.x
    assert len(section.placement.attachments) == 2
    registry = resources[0]
    input_ = section.inputs[0]
    source, _ = endpoint(section.placement, input_.object_id, input_.port, registry)
    sink, _ = endpoint(section.placement, output.object_id, output.port, registry)
    grid = registry.limits.hologram_grid_cm
    assert grid is not None
    displacement = (sink[1] - source[1]) / grid
    assert displacement == pytest.approx(round(displacement))


def test_manufacturer_ingredients_remain_disjoint_until_machine_ports(resources: Resources) -> None:
    requested = group(
        "Build_ManufacturerMk1_C",
        "Recipe_Computer_C",
        2,
        {
            "circuit-board": Fraction(1, 3),
            "cable": Fraction(2, 3),
            "plastic": Fraction(1),
            "screw": Fraction(4, 3),
        },
        {"computer": Fraction(1, 24)},
    )
    section = build(requested, resources)
    machines = {machine.id for machine in section.placement.machines}
    adjacency: defaultdict[int, set[int]] = defaultdict(set)
    machine_ports: defaultdict[int, set[tuple[int, str]]] = defaultdict(set)
    for link in section.placement.links:
        for here, there in ((link.a, link.b), (link.b, link.a)):
            if there[0] in machines:
                machine_ports[here[0]].add(there)
            elif here[0] not in machines:
                adjacency[here[0]].add(there[0])
    networks: list[set[int]] = []
    all_machine_inputs: set[tuple[int, str]] = set()
    for port in section.inputs:
        reached: set[int] = set()
        pending = [port.object_id]
        while pending:
            node = pending.pop()
            if node in reached:
                continue
            reached.add(node)
            pending.extend(adjacency[node] - reached)
        assert all(not (reached & previous) for previous in networks)
        networks.append(reached)
        ports = {ref for node in reached for ref in machine_ports[node]}
        assert {object_id for object_id, _ in ports} == machines
        assert len(ports) == len(machines)
        assert not (ports & all_machine_inputs)
        all_machine_inputs.update(ports)
        assert {belt.item_id for belt in section.placement.belts if belt.id in reached} == {
            port.item_id
        }
        assert port.items_per_second == requested.row_inputs[port.item_id]
    assert len(section.outputs) == 1


def test_capacity_refuses_combined_spine_even_when_each_row_fits(resources: Resources) -> None:
    requested = group(
        "Build_ConstructorMk1_C",
        "Recipe_IronRod_C",
        6,
        {"iron-ingot": Fraction(1, 4)},
        {"iron-rod": Fraction(1, 4)},
    )
    with pytest.raises(SectionError) as caught:
        build(requested, resources, capacity=Fraction(1))
    assert caught.value.cause == "capacity"


def test_multiple_supported_product_ports_do_not_duplicate_production(resources: Resources) -> None:
    registry, lab_map, box = resources
    machine = registry.buildables["Build_ConstructorMk1_C"]
    output = next(
        port for port in machine.ports if port.kind == "belt" and port.direction == "output"
    )
    # An otherwise ordinary production building with two actual solid outputs.
    # The shipped target machines have one; the contract must not clone machines
    # if a registry-backed machine provides more than one.
    machine = replace(
        machine,
        ports=(
            *(port for port in machine.ports if port != output),
            replace(output, name="ProductA", translation=(-200, 300, 100)),
            replace(output, name="ProductB", translation=(200, 300, 100)),
        ),
    )
    registry = replace(registry, buildables={**registry.buildables, machine.class_name: machine})
    requested = group(
        machine.class_name,
        "Recipe_IronRod_C",
        2,
        {"iron-ingot": Fraction(1, 4)},
        {"iron-rod": Fraction(1, 8), "iron-plate": Fraction(1, 16)},
    )
    section = build(requested, (registry, lab_map, box))
    assert len(section.placement.machines) == requested.count
    assert {
        port.item_id: port.items_per_second for port in section.outputs
    } == requested.row_outputs
    assert len({port.object_id for port in section.outputs}) == 2


@pytest.mark.parametrize("configured", [False, True])
def test_two_by_two_shared_feed_and_wired_machine_corners(
    resources: Resources, configured: bool
) -> None:
    registry, lab_map, _ = resources
    frame = designer("mk2", registry)
    ids = count(1)
    machine = "Build_ConstructorMk1_C"
    requested = (
        group(
            machine,
            "Recipe_IronRod_C",
            4,
            {"iron-ingot": Fraction(1, 4)},
            {"iron-rod": Fraction(1, 4)},
        )
        if configured
        else UnconfiguredRow(machine, 4)
    )
    section = build_section(
        requested,
        frame,
        registry,
        lab_map,
        belt_tiers=[BeltTier(item_id="conveyor-belt-mk1", items_per_second=Fraction(1))],
        ids=ids,
        deadline=inf,
        row_count=2,
        machine_gap_cm=0,
        belt_gap_cm=90,
        collector_turn="belt",
        power_policy=PerMachinePower("rear-left"),
        pole_class="Build_PowerPoleMk1_C",
    )
    p = section.placement
    assert len(section.inputs) == len(section.outputs) == 1
    for port in (*section.inputs, *section.outputs):
        assert port.items_per_second == (1 if configured else 0)
        assert bool(port.item_id) == configured
    assert Counter(a.class_name for a in p.attachments) == {SPLITTER_CLASS: 2, MERGER_CLASS: 5}
    assert len(p.belts) == 13 and len(p.links) == 26 and not p.lifts
    assert len(p.machines) == len(p.poles) == 4 and len(p.wires) == 7
    assert Counter(m.pose.yaw_deg for m in p.machines) == {0: 2, 180: 2}
    assert p.machines[1].pose.x - p.machines[0].pose.x == pytest.approx(800)
    # Follow each input back to its splitter and each output to its merger.
    source = {link.b[0]: link.a[0] for link in p.links}
    sink = {link.a[0]: link.b[0] for link in p.links}
    inputs: list[int] = []
    outputs: list[int] = []
    pairs = {(w.link.a[0], w.link.b[0]) for w in p.wires}
    for actor, pole in zip(p.machines, p.poles, strict=True):
        assert bool(actor.recipe_class) == configured
        assert (pole.id, actor.id) in pairs
        side = 1 if actor.pose.yaw_deg == 0 else -1
        assert (pole.pose.x - actor.pose.x) * side == pytest.approx(350)
        assert (pole.pose.y - actor.pose.y) * side == pytest.approx(-550)
        inputs.append(source[source[actor.id]])
        outputs.append(sink[sink[actor.id]])
        for obj_id, kind in ((inputs[-1], SPLITTER_CLASS), (outputs[-1], MERGER_CLASS)):
            node = p.by_id(obj_id)
            assert isinstance(node, AttachmentObj) and node.class_name == kind
            assert node.pose.x == actor.pose.x
            (body,) = attachment_boxes(node, registry)
            gap = abs(actor.pose.y - body.centre[1]) - body.reach[1] - 500
            assert 90 <= gap < 94
    assert sorted(Counter(inputs).values()) == [2, 2]
    assert len(set(outputs)) == 4
    collector = section.outputs[0].object_id
    curves = [b for b in p.belts if sink[b.id] == collector]
    assert len(curves) == 2
    assert all(len(b.points) > 2 and source[b.id] in outputs for b in curves)
    assert (p.poles[0].id, p.poles[3].id) in pairs
    supported = replace(p, foundations=foundations(frame, registry, ids))
    report = validate(supported, None, registry, library=template_library())
    assert not report.errors
    assert {"power.wires", "roundtrip", "ports.position"} <= set(report.checks_run)


def test_corner_splitters_preserve_the_collector_and_mk1_belts() -> None:
    from examples.constructor_duo import constructor_2x2

    p = constructor_2x2()
    assert Counter(a.class_name for a in p.attachments) == {SPLITTER_CLASS: 4, MERGER_CLASS: 5}
    assert len(p.belts) == 15 and len(p.links) == 30 and len(p.wires) == 7
    assert all(b.class_name == "Build_ConveyorBeltMk1_C" and len(b.points) == 2 for b in p.belts)
    collector = min(
        (a for a in p.attachments if a.class_name == MERGER_CLASS), key=lambda a: a.pose.x
    )
    corners = [a for a in p.attachments if a.class_name == SPLITTER_CLASS and a.pose.x < -800]
    assert collector.pose.x == -1091
    assert {a.pose.y for a in corners} == {-1600, 1600}
    for corner in corners:
        assert corner.pose.x == collector.pose.x
        (belt,) = [link.b[0] for link in p.links if link.a[0] == corner.id]
        assert any(link.a[0] == belt and link.b[0] == collector.id for link in p.links)


def test_two_rows_are_required_when_requested(resources: Resources) -> None:
    registry, lab_map, _ = resources
    frame = designer("mk1", registry)
    requested = UnconfiguredRow("Build_ConstructorMk1_C", 4)
    tiers = [BeltTier(item_id="conveyor-belt-mk1", items_per_second=Fraction(1))]
    with pytest.raises(SectionError, match=r"2\+2 section needs") as caught:
        build_section(
            requested,
            frame,
            registry,
            lab_map,
            belt_tiers=tiers,
            ids=count(1),
            deadline=inf,
            machine_gap_cm=0,
            belt_gap_cm=90,
            row_count=2,
        )
    assert caught.value.cause == "bounds"
    fallback = build_section(
        requested,
        frame,
        registry,
        lab_map,
        belt_tiers=tiers,
        ids=count(1),
        deadline=inf,
        machine_gap_cm=0,
        belt_gap_cm=90,
    )
    assert {m.pose.yaw_deg for m in fallback.placement.machines} == {0}
    for gap in (-1.0, inf, float("nan")):
        with pytest.raises(SectionError, match="belt_gap_cm"):
            build_section(
                requested,
                frame,
                registry,
                lab_map,
                belt_tiers=tiers,
                ids=count(1),
                deadline=inf,
                belt_gap_cm=gap,
            )
    with pytest.raises(SectionError, match="one belt input"):
        build_section(
            UnconfiguredRow("Build_AssemblerMk1_C", 4),
            frame,
            registry,
            lab_map,
            belt_tiers=tiers,
            ids=count(1),
            deadline=inf,
        )
