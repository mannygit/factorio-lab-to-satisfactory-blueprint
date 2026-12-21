"""Clone objects out of the fixture blueprints into a blueprint we author.

Nothing here invents an object. A buildable the game writes carries properties
this project does not model -- a ``PlayerInfoHandle``, a customization struct,
cached factory-leg offsets -- so the way to author one is to copy an object the
game wrote and change the few things that are ours: where it stands, what it is
called, what it is wired to, and which recipe it runs.

:class:`TemplateLibrary` collects one such object per buildable class from the
fixture corpus and :meth:`TemplateLibrary.instantiate` stamps out copies of it.
A copy keeps everything but the links back into the blueprint it came from:
those name objects the new file does not contain, so every reference into the
source level is rewritten (when it points inside the copied actor) or dropped
(when it points anywhere else), and splines start empty. "Every reference" means
every one the property tree exposes -- object values, array elements and struct
fields. A ``MapProperty`` or ``SetProperty`` value is carried as raw bytes by
:mod:`flab2bp.sfy.properties`, so a reference inside one would be invisible
here; no object in the fixture corpus has either.

Everything authored here is in the modern (save version 58 and up) tag format,
because that is the family :data:`TEMPLATE_MIN_SAVE_VERSION` admits as a
template. ``write_object_data`` refuses a property whose tag is in the file's
other format, so a tag built wrongly fails loudly at write time.
"""

from __future__ import annotations

from array import array
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import cast

from flab2bp.sfy.archive import ObjectRef, Reader, Writer
from flab2bp.sfy.codec import Blueprint, read_sbp_file
from flab2bp.sfy.header import BlueprintHeader, ItemAmount, SaveObjectVersionData
from flab2bp.sfy.objects import ACTOR, ObjectData, ObjectHeader, Transform
from flab2bp.sfy.properties import (
    TAG_NATIVE_SERIALIZE,
    Array,
    Float,
    Int,
    LinearColor,
    Object,
    Property,
    PropertyList,
    SoftObject,
    Str,
    Struct,
    Tag,
    Value,
    Vector,
)
from flab2bp.sfy.query import find
from flab2bp.sfy.registry import Registry
from flab2bp.sfy.trailers import trailer_for_new
from flab2bp.sfy.versions import BLUEPRINT_HEADER_VERSION

__all__ = [
    "BLUEPRINT_HEADER_VERSION",
    "DEFAULT_SAVE_VERSION",
    "ITEM_DESCRIPTOR_CLASS",
    "LEVEL",
    "SPLINE_POINT_FIELD_TAGS",
    "STRAIGHT_TANGENT_HALF",
    "STRAIGHT_TANGENT_MAX_CM",
    "STRAIGHT_TANGENT_MIN_CM",
    "TEMPLATE_MIN_SAVE_VERSION",
    "Template",
    "TemplateError",
    "TemplateLibrary",
    "apply_recipe",
    "assemble",
    "connect",
    "set_recipe",
    "set_spline",
    "straight_spline",
]

LEVEL = "Persistent_Level"
"""The only level a blueprint's objects live in."""

ACTOR_PATH_PREFIX = f"{LEVEL}:PersistentLevel."

TEMPLATE_MIN_SAVE_VERSION = 58
"""Templates come from this save version up: the 1.0-and-later class family,
with the modern property tag, which is what a blueprint written today needs."""

DEFAULT_SAVE_VERSION = 60

SPLINE_POINT_FIELD_TAGS: tuple[Tag, ...] = tuple(
    Tag(name, "StructProperty", 0, struct_name="Vector").as_modern(TAG_NATIVE_SERIALIZE)
    for name in ("Location", "ArriveTangent", "LeaveTangent")
)
"""The three tags inside one ``SplinePointData``, as the game writes them.

``Vector`` is natively serialised, hence the flag, and it lives in
``/Script/CoreUObject``, which :data:`~flab2bp.sfy.properties.TYPE_PACKAGES`
knows. A test compares these against a fixture belt's own tags."""

ITEM_DESCRIPTOR_CLASS = "/Script/FactoryGame.FGItemDescriptor"
"""The item-descriptor base class, which an inventory slot allows when it allows
anything.

``AFGBuildableManufacturer::SetUpInventoryFilters`` puts this class on every
slot past the last ingredient or product -- ``0x549f83`` and ``0x54a6a1`` call
``Z_Construct_UClass_UFGItemDescriptor_NoRegister`` and hand the result to
``SetAllowedItemOnIndex``; see the ``manufacturer.inventory_filters`` rule. The
spelling is Unreal's own path for a native class, ``/Script/<module>.<class>``,
which is how the codec reads one out of a blueprint and how it writes one back."""

CONNECTED_COMPONENT = "mConnectedComponent"
SPLINE_DATA = "mSplineData"
BUILT_WITH_RECIPE = "mBuiltWithRecipe"
CURRENT_RECIPE = "mCurrentRecipe"
ALLOWED_ITEMS = "mAllowedItemDescriptors"

_CONNECTED_COMPONENT_TAG = Tag(CONNECTED_COMPONENT, "ObjectProperty", 0).as_modern()


class TemplateError(ValueError):
    """A template could not be built, copied or assembled."""


@dataclass(frozen=True, slots=True)
class Template:
    """One actor the game wrote, with the components it owns, ready to copy."""

    header: ObjectHeader
    data: ObjectData
    components: tuple[tuple[ObjectHeader, ObjectData], ...]


@dataclass(frozen=True, slots=True)
class TemplateLibrary:
    """One template per buildable class, taken from the fixture blueprints."""

    templates: dict[str, Template]
    # A configured manufacturer's inventory filters belong to its recipe.
    # Keep a genuine blank alongside the usual first template where available.
    unconfigured: dict[str, Template] = field(default_factory=dict)

    @property
    def classes(self) -> tuple[str, ...]:
        """Every class the library can stamp out, in insertion order."""
        return tuple(self.templates)

    @classmethod
    def from_fixtures(cls, paths: Iterable[Path]) -> TemplateLibrary:
        """Scan blueprints and keep the first actor seen of each class.

        Only files at :data:`TEMPLATE_MIN_SAVE_VERSION` or newer are scanned:
        an older blueprint's objects are in the classic tag format and describe
        a pre-1.0 class family, so they are not a template for a file the
        current game will load.
        """
        templates: dict[str, Template] = {}
        unconfigured: dict[str, Template] = {}
        for path in paths:
            bp = read_sbp_file(path)
            if bp.header.save_version < TEMPLATE_MIN_SAVE_VERSION:
                continue
            index = {h.path: (h, d) for h, d in bp.objects}
            for h, d in bp.objects:
                if h.kind != ACTOR or h.class_name in unconfigured:
                    continue
                recipe = find(d.properties, CURRENT_RECIPE)
                blank = (
                    (recipe is None or (isinstance(recipe, Object) and recipe.ref.is_null))
                    and find(d.properties, "mInputInventory") is not None
                    and find(d.properties, "mOutputInventory") is not None
                )
                if h.class_name in templates and not blank:
                    continue
                refs = d.components or ()
                if any(ref.path not in index for ref in refs):
                    continue  # an actor whose components are not all in the file
                template = Template(h, d, tuple(index[r.path] for r in refs))
                templates.setdefault(h.class_name, template)
                if blank:
                    unconfigured[h.class_name] = template
        _add_modern_pump(templates)
        _add_modern_small_wide_sign(templates)
        _add_modern_painted_beam(templates)
        return cls(templates, unconfigured)

    def instantiate(
        self,
        class_name: str,
        name_id: int,
        transform: Transform,
        *,
        connections: tuple[ObjectRef, ObjectRef] | None = None,
        unconfigured: bool = False,
    ) -> tuple[tuple[ObjectHeader, ObjectData], ...]:
        """A fresh copy of one template actor and its components.

        The actor is named ``<class>_<name_id>`` the way the game names one and
        its components ``<actor path>.<component name>``. Everything else is the
        template's, except the transform, which is the caller's, the references,
        which are remapped (see :func:`_map_value`), and the trailer, which is
        built fresh rather than copied so that nothing the template happened to
        be carrying -- items on a belt, a power line's wire state -- rides along.

        ``connections`` is the one thing a fresh trailer cannot work out for
        itself: a power line's trailer IS the two circuit connections it joins,
        and only the placement knows which. Passing them here is what lets a wire
        be stamped the same way every other object is;
        :func:`~flab2bp.sfy.trailers.trailer_for_new` refuses them on any other
        class, so they cannot be handed to something that has no use for them.
        """
        try:
            template = (self.unconfigured if unconfigured else self.templates)[class_name]
        except KeyError:
            kind = "unconfigured " if unconfigured else ""
            raise TemplateError(f"no {kind}template for {class_name}") from None
        old_path = template.header.path
        new_path = f"{ACTOR_PATH_PREFIX}{class_name}_{name_id}"
        out: list[tuple[ObjectHeader, ObjectData]] = [
            (
                replace(template.header, path=new_path, transform=_stored(transform)),
                replace(
                    template.data,
                    components=tuple(
                        ObjectRef(LEVEL, f"{new_path}.{h.name}") for h, _ in template.components
                    ),
                    properties=_instance_properties(template.data.properties, old_path, new_path),
                    trailer=trailer_for_new(class_name, ACTOR, connections),
                ),
            )
        ]
        for h, d in template.components:
            out.append(
                (
                    replace(h, path=f"{new_path}.{h.name}", parent=new_path),
                    replace(
                        d,
                        properties=_instance_properties(d.properties, old_path, new_path),
                        trailer=trailer_for_new(h.class_name, h.kind),
                    ),
                )
            )
        return tuple(out)


_SIGN_LAYOUT_DIRECTORY = "/Game/FactoryGame/Interface/UI/InGame/Signs/SignLayouts/"
_SIGN_LAYOUTS = frozenset({"BPW_Sign4x1_3", "BPW_Sign4x1_5"})
_SIGN_TEXT = "mPrefabTextElementSaveData"
_SIGN_PREFAB = "mSoftActivePrefabLayout"
_SIGN_ICONS = ("mPrefabIconElementSaveData", "mGlobalPrefabIconElementSaveData")


def _set_sign(data: ObjectData, text: str, label: str, layout: str) -> ObjectData:
    """Replace all donor content using the game's native text-array envelopes.

    The paired connection signs use the two text-only 4x1 layouts observed in
    ``6xIron Plate + Storage.sbp``. Its soft asset path is three FStrings:
    package path, generated class name, and an empty subobject path. Modern
    corpus signs use exactly the same value encoding under a modern tag.
    """
    if layout not in _SIGN_LAYOUTS:
        raise TemplateError(f"unsupported connection sign layout {layout!r}")
    current = find(data.properties, _SIGN_TEXT)
    if not isinstance(current, Array):
        raise TemplateError("sign template has no native text element array")
    elements = []
    for name, text_value in (("Name", text), ("Label", label)):
        source = next(
            (
                element
                for element in current.items
                if isinstance(element, Struct) and find(element.fields, "ElementName") == Str(name)
            ),
            None,
        )
        if source is None or not isinstance(find(source.fields, "Text"), Str):
            raise TemplateError(f"sign template lacks the native {name!r} text element")
        elements.append(
            replace(
                source,
                fields=tuple(
                    replace(prop, value=Str(text_value)) if prop.tag.name == "Text" else prop
                    for prop in source.fields
                ),
            )
        )
    data = _set_property(data, _SIGN_TEXT, replace(current, items=tuple(elements)))
    writer = Writer()
    writer.fstring(_SIGN_LAYOUT_DIRECTORY + layout)
    writer.fstring(layout + "_C")
    writer.fstring("")
    data = _set_property(data, _SIGN_PREFAB, SoftObject(writer.getvalue()))
    for name in _SIGN_ICONS:
        icons = find(data.properties, name)
        if isinstance(icons, Array):
            data = _set_property(data, name, replace(icons, items=()))
    return data


def _sign_content(data: ObjectData) -> tuple[str, str, str]:
    """Read the authored text, label and native prefab short name."""
    text = find(data.properties, _SIGN_TEXT)
    prefab = find(data.properties, _SIGN_PREFAB)
    if not isinstance(text, Array) or not isinstance(prefab, SoftObject):
        raise TemplateError("sign has no native text array or prefab asset")
    content = {}
    for element in text.items:
        if not isinstance(element, Struct):
            raise TemplateError("sign text array contains a non-struct element")
        name = find(element.fields, "ElementName")
        value = find(element.fields, "Text")
        if not isinstance(name, Str) or not isinstance(value, Str):
            raise TemplateError("sign text element has no string name or text")
        content[name.v] = value.v
    if content.keys() != {"Name", "Label"}:
        raise TemplateError("connection sign must contain only Name and Label text")
    reader = Reader(prefab.raw)
    package, asset, subobject = reader.fstring(), reader.fstring(), reader.fstring()
    reader.expect_end()
    layout = asset.removesuffix("_C")
    if (
        layout not in _SIGN_LAYOUTS
        or asset != layout + "_C"
        or package != _SIGN_LAYOUT_DIRECTORY + layout
        or subobject
    ):
        raise TemplateError("sign uses an unsupported prefab asset")
    return content["Name"], content["Label"], layout


def _add_modern_small_wide_sign(templates: dict[str, Template]) -> None:
    """Use a current widget-sign envelope for the reference's 3m label sign.

    The modern corpus has SmallVeryWide signs but no SmallWide. Both are
    FGBuildableWidgetSign with no components; the reference's class, recipe,
    text-only layouts and orange/black colors are preserved, not its classic
    property tags. The registry supplies the genuine SmallWide build cost.
    """
    class_name = "Build_StandaloneWidgetSign_SmallWide_C"
    if class_name in templates:
        return
    donor = templates.get("Build_StandaloneWidgetSign_SmallVeryWide_C")
    if donor is None:
        return
    path = f"{ACTOR_PATH_PREFIX}{class_name}_0"
    header = replace(
        donor.header,
        path=path,
        class_path=(
            "/Game/FactoryGame/Buildable/Factory/SignDigital/"
            "Build_StandaloneWidgetSign_SmallWide.Build_StandaloneWidgetSign_SmallWide_C"
        ),
    )
    names = {
        _SIGN_TEXT,
        _SIGN_PREFAB,
        *_SIGN_ICONS,
        "mForegroundColor",
        "mBackgroundColor",
        "mCustomizationData",
        BUILT_WITH_RECIPE,
    }
    data = replace(
        donor.data,
        components=(),
        properties=tuple(prop for prop in donor.data.properties if prop.tag.name in names),
        trailer=trailer_for_new(class_name, ACTOR),
    )
    data = _set_property(
        data,
        BUILT_WITH_RECIPE,
        Object(
            ObjectRef(
                "",
                "/Game/FactoryGame/Recipes/Buildings/"
                "Recipe_StandaloneWidgetSign_SmallWide.Recipe_StandaloneWidgetSign_SmallWide_C",
            )
        ),
    )
    data = _set_property(
        data,
        "mForegroundColor",
        LinearColor(0.7835379838943481, 0.2917709946632385, 0.057805001735687256, 1.0),
    )
    data = _set_property(data, "mBackgroundColor", LinearColor(0.0, 0.0, 0.0, 1.0))
    foreground_tag = next(p.tag for p in data.properties if p.tag.name == "mForegroundColor")
    data = _set_property(
        data,
        "mAuxilaryColor",
        LinearColor(0.0, 0.0, 0.0, 1.0),
        replace(foreground_tag, name="mAuxilaryColor"),
    )
    customization = find(data.properties, "mCustomizationData")
    if not isinstance(customization, Struct):
        raise TemplateError("modern sign template lacks native customization data")
    swatch = next((prop for prop in customization.fields if prop.tag.name == "SwatchDesc"), None)
    if swatch is None:
        raise TemplateError("modern sign template lacks a native swatch property")
    data = _set_property(
        data,
        "mCustomizationData",
        replace(
            customization,
            fields=(
                replace(
                    swatch,
                    value=Object(
                        ObjectRef(
                            "",
                            "/Game/FactoryGame/Buildable/-Shared/Customization/Swatches/"
                            "SwatchDesc_Slot0.SwatchDesc_Slot0_C",
                        )
                    ),
                ),
            ),
        ),
    )
    data = _set_sign(data, "", "A", "BPW_Sign4x1_3")
    templates[class_name] = Template(header, data, ())


def _add_modern_painted_beam(templates: dict[str, Template]) -> None:
    """Apply the reference's painted beam asset to a current native beam envelope.

    The reference's save-46 actor has mLength, swatch 1 and its painted recipe.
    Both beam assets are FGBuildableBeam, with no components; only modern typed
    properties are copied from the corpus, never the reference's classic tags.
    """
    class_name = "Build_Beam_Painted_C"
    if class_name in templates:
        return
    donor = templates.get("Build_Beam_C")
    if donor is None:
        return
    path = f"{ACTOR_PATH_PREFIX}{class_name}_0"
    header = replace(
        donor.header,
        path=path,
        class_path=(
            "/Game/FactoryGame/Prototype/Buildable/Beams/Build_Beam_Painted.Build_Beam_Painted_C"
        ),
    )
    data = replace(
        donor.data,
        components=(),
        properties=tuple(
            prop
            for prop in donor.data.properties
            if prop.tag.name in {"mLength", "mCustomizationData", BUILT_WITH_RECIPE}
        ),
        trailer=trailer_for_new(class_name, ACTOR),
    )
    data = _set_property(
        data,
        BUILT_WITH_RECIPE,
        Object(
            ObjectRef(
                "",
                "/Game/FactoryGame/Prototype/Buildable/Beams/"
                "Recipe_Beam_Painted.Recipe_Beam_Painted_C",
            )
        ),
    )
    customization = find(data.properties, "mCustomizationData")
    if not isinstance(customization, Struct):
        raise TemplateError("modern beam template lacks native customization data")
    swatch = next((prop for prop in customization.fields if prop.tag.name == "SwatchDesc"), None)
    if swatch is None:
        raise TemplateError("modern beam template lacks a native swatch property")
    data = _set_property(
        data,
        "mCustomizationData",
        replace(
            customization,
            fields=(
                replace(
                    swatch,
                    value=Object(
                        ObjectRef(
                            "",
                            "/Game/FactoryGame/Buildable/-Shared/Customization/Swatches/"
                            "SwatchDesc_Slot1.SwatchDesc_Slot1_C",
                        )
                    ),
                ),
            ),
        ),
    )
    templates[class_name] = Template(header, data, ())


def _add_modern_pump(templates: dict[str, Template]) -> None:
    """Construct a modern Mk2 pump from typed, current component envelopes.

    FGBuildablePipelinePump inherits PipelineAttachment (the junction's factory
    base). Its saved pump-only flow limits default in the current class and are
    not copied from a running pump. The shipped pump asset supplies head/power,
    port transforms and input/output direction. No classic property or opaque
    payload is transplanted.
    """
    class_name = "Build_PipelinePumpMk2_C"
    if class_name in templates:
        return
    donor = templates.get("Build_PipelineJunction_Cross_C")
    if donor is None:
        return
    power = next(
        (
            component
            for template in templates.values()
            for component in template.components
            if component[0].class_name == "FGPowerConnectionComponent"
        ),
        None,
    )
    if power is None:
        return
    components = {header.name: (header, data) for header, data in donor.components}
    if not {"Connection0", "Connection1", "powerInfo"} <= components.keys():
        raise TemplateError(
            "modern junction lacks the typed component envelopes needed by Mk2 pump"
        )
    path = f"{ACTOR_PATH_PREFIX}{class_name}_0"
    class_path = (
        "/Game/FactoryGame/Buildable/Factory/PipePumpMk2/"
        "Build_PipelinePumpMK2.Build_PipelinePumpMk2_C"
    )
    header = replace(donor.header, class_path=class_path, path=path)
    props = tuple(
        prop
        for prop in _instance_properties(donor.data.properties, donor.header.path, path)
        if prop.tag.name in {"mCustomizationData", "mColorSlot"}
    )
    data = replace(donor.data, properties=props, trailer=trailer_for_new(class_name, ACTOR))
    for name, ref in (
        ("mPowerInfo", ObjectRef(LEVEL, f"{path}.powerInfo")),
        ("mInventoryPotential", ObjectRef.NULL),
        (
            BUILT_WITH_RECIPE,
            ObjectRef(
                "",
                "/Game/FactoryGame/Recipes/Buildings/Recipe_PipelinePumpMK2.Recipe_PipelinePumpMK2_C",
            ),
        ),
    ):
        data = _set_property(data, name, Object(ref), Tag(name, "ObjectProperty", 0).as_modern())
    out = []
    for name, (component_header, component_data) in (
        ("Connection0", components["Connection0"]),
        ("powerInfo", components["powerInfo"]),
        ("Connection1", components["Connection1"]),
        ("PowerInput", power),
    ):
        component_header = replace(component_header, path=f"{path}.{name}", parent=path)
        component_data = replace(
            component_data,
            properties=(),
            trailer=trailer_for_new(component_header.class_name, component_header.kind),
        )
        out.append((component_header, component_data))
    data = replace(data, components=tuple(ObjectRef(LEVEL, h.path) for h, _ in out))
    templates[class_name] = Template(header, data, tuple(out))


def connect(
    a: ObjectData, a_path: str, b: ObjectData, b_path: str
) -> tuple[ObjectData, ObjectData]:
    """Wire two connection components to each other.

    Each side's ``mConnectedComponent`` is set to the other's instance path.
    ``ObjectData`` carries no path of its own, which is why both are passed in.
    """
    return (
        _set_property(
            a, CONNECTED_COMPONENT, Object(ObjectRef(LEVEL, b_path)), _CONNECTED_COMPONENT_TAG
        ),
        _set_property(
            b, CONNECTED_COMPONENT, Object(ObjectRef(LEVEL, a_path)), _CONNECTED_COMPONENT_TAG
        ),
    )


STRAIGHT_TANGENT_HALF = 0.5
"""The fraction of a straight run's length its inner tangents start at, before
the clamp: ``0xafcf0d`` ``mulsd xmm0, 0.5`` in
``FSplineUtils::BuildStraightSpline2D`` (and ``0xafd2a5`` in its 3D twin)."""

STRAIGHT_TANGENT_MIN_CM = 50.0
"""The floor that half-length is clamped up to, in centimetres: ``0xafcf1d``
``maxsd xmm0, 50.0`` (``0xafd2b5`` in the 3D builder). A 60 cm run gets 50 cm
tangents, not 30."""

STRAIGHT_TANGENT_MAX_CM = 600.0
"""How long the inner tangents of a straight conveyor run are: half its length,
clamped between 50 and 600 centimetres. This constant is the ceiling --
``0xafcf15`` ``minsd xmm0, 600.0`` -- and the docstring for all three.

Read out of the game, not off a blueprint. ``FSplineUtils::BuildStraightSpline2D``
(``0xafcf0d`` ``mulsd 0.5``, ``0xafcf15`` ``minsd 600.0``, ``0xafcf1d``
``maxsd 50.0``) and its 3D twin scale the unit run direction by that, and the
belt hologram's ``AutoRouteSpline`` is what calls them. See the
``belt.straight_tangents`` rule in ``data/hologram_rules.json``."""


def straight_spline(
    direction: tuple[float, float, float], length: float
) -> tuple[tuple[Vector, Vector, Vector], ...]:
    """A two-point straight conveyor spline, shaped the way the game shapes one.

    ``direction`` is a unit vector and the points are in the belt actor's own
    frame, so a belt placed at its first point starts at the local origin.

    The shape is ``AFGConveyorBeltHologram::AutoRouteSpline``'s, through
    ``FSplineBuilder`` -- see the ``belt.straight_tangents`` rule. ``Start``
    (``0xb220b0``) normalises the tangent it is given into *both* of the first
    point's tangents, so the outer ones are unit vectors;
    ``BuildStraightSpline2D`` scales the run direction by
    ``clamp(length / 2, 50, 600)`` and ``AddSegment`` (``0xaf1e80``) rescales
    the first point's leave tangent to that length and gives the second point
    that tangent to arrive on and its unit direction to leave by. A 400 cm run
    is ``(1, 200, 200, 1)``.
    """
    x, y, z = direction
    inner_length = min(
        max(length * STRAIGHT_TANGENT_HALF, STRAIGHT_TANGENT_MIN_CM), STRAIGHT_TANGENT_MAX_CM
    )
    unit = Vector(x, y, z)
    inner = Vector(x * inner_length, y * inner_length, z * inner_length)
    end = Vector(x * length, y * length, z * length)
    return ((Vector(0.0, 0.0, 0.0), unit, inner), (end, inner, unit))


def set_spline(belt: ObjectData, points: Sequence[tuple[Vector, Vector, Vector]]) -> ObjectData:
    """Replace a conveyor's ``mSplineData`` with ``(location, arrive, leave)`` triples.

    The locations are in the belt actor's own frame, so a belt placed at its
    first point starts its spline at the origin. The array keeps the template's
    own tag; the points are built with :data:`SPLINE_POINT_FIELD_TAGS`.

    What a *straight* run's triples are is a fact about the game rather than a
    choice: :func:`straight_spline` builds them the way the belt hologram's own
    router does.
    """
    current = find(belt.properties, SPLINE_DATA)
    if not isinstance(current, Array):
        raise TemplateError(f"{SPLINE_DATA} is not an array on this object")
    items = tuple(
        Struct(
            "SplinePointData",
            tuple(
                Property(tag, value)
                for tag, value in zip(SPLINE_POINT_FIELD_TAGS, triple, strict=True)
            ),
        )
        for triple in points
    )
    return _set_property(belt, SPLINE_DATA, replace(current, items=items))


def set_recipe(machine: ObjectData, recipe_class_path: str) -> ObjectData:
    """Point a manufacturer's ``mCurrentRecipe`` at a recipe asset.

    This is half of changing a machine's recipe, and it is the half
    ``AFGBuildableManufacturer::SetRecipe`` (``0x548d10``) does last: the
    inventory filters live on the machine's inventory *components*, and the
    game rewrites them from the new recipe immediately afterwards
    (``0x548f5b``, the call to ``SetUpInventoryFilters``). So use
    :func:`apply_recipe` over a whole instantiated actor unless you are certain
    the filters already agree.
    """
    return _set_property(machine, CURRENT_RECIPE, Object(ObjectRef("", recipe_class_path)))


def apply_recipe(
    objects: Sequence[tuple[ObjectHeader, ObjectData]],
    recipe_class_path: str,
    registry: Registry,
) -> tuple[tuple[ObjectHeader, ObjectData], ...]:
    """Run ``recipe_class_path`` on an instantiated manufacturer.

    A recipe sets the actor's ``mCurrentRecipe``, both inventory filters, and
    each factory pipe's global inventory access index. Changing only the actor
    leaves filters and fluid destinations describing the template's old recipe.

    What the filters have to hold is what the game writes into them.
    ``AFGBuildableManufacturer::SetRecipe`` (``0x548d10``) calls
    ``SetUpInventoryFilters`` (``0x549a70``), which walks each inventory once
    per *slot* and calls
    ``UFGInventoryComponent::SetAllowedItemOnIndex(i, class)`` with the
    recipe's i-th ingredient -- or its i-th product, for the output inventory --
    while there is one, and with ``UFGItemDescriptor`` itself, the wildcard, on
    every slot past the last. See the ``manufacturer.inventory_filters`` rule in
    ``data/hologram_rules.json`` for the instructions.

    So the input filter is the recipe's ingredients in recipe order and the
    output filter is its products in recipe order, each padded to the machine's
    own slot count with the wildcard. How many slots there are belongs to the
    machine, not to the recipe. Slot count and ``mArbitrarySlotSizes`` remain
    template-shaped in the file. At startup, BeginPlay (0x5213fc) calls
    CreateInventories (0x528210), which rebuilds access indices, arbitrary fluid
    slot sizes and filters from the selected recipe before production.

    AssignInputAccessIndices (0x51ec70) and AssignOutputAccessIndices (0x51f180)
    reset pipe indices to -1, then use each fluid's index in the WHOLE ingredient
    or product list (input 0x51eef0..ef02, output 0x51f420..436). Unused pipe
    ports stay disabled. Item form comes from the registry's shipped Docs data.
    """
    if not objects:
        raise TemplateError("apply_recipe needs the actor and its components")
    actor_header, actor_data = objects[0]
    recipe = registry.recipes.get(recipe_class_path.rsplit(".", 1)[-1])
    if recipe is None:
        raise TemplateError(f"the registry has no recipe {recipe_class_path}")
    if recipe.producers and actor_header.class_name not in recipe.producers:
        raise TemplateError(
            f"{actor_header.class_name} does not produce {recipe.class_name}; "
            f"the registry says {', '.join(recipe.producers)} do"
        )
    actor_data = set_recipe(actor_data, recipe_class_path)
    wanted = {
        _inventory_path(actor_header, actor_data, "mInputInventory"): [
            item for item, _ in recipe.ingredients
        ],
        _inventory_path(actor_header, actor_data, "mOutputInventory"): [
            item for item, _ in recipe.products
        ],
    }
    pipe_indices: dict[str, int] = {}
    buildable = registry.buildables[actor_header.class_name]
    for direction, amounts in (("input", recipe.ingredients), ("output", recipe.products)):
        indices = [index for index, (item, _) in enumerate(amounts) if item in registry.fluid_items]
        ports = [
            port for port in buildable.ports if port.kind == "pipe" and port.direction == direction
        ]
        if len(indices) > len(ports):
            raise TemplateError(
                f"{actor_header.class_name} has too few {direction} pipe connections "
                f"for {recipe.class_name}"
            )
        for ordinal, port in enumerate(ports):
            pipe_indices[port.name] = indices[ordinal] if ordinal < len(indices) else -1
    out = [(actor_header, actor_data)]
    for header, data in objects[1:]:
        items = wanted.get(header.path)
        if items is not None:
            data = _set_filter(header, data, items, registry)
        if header.name in pipe_indices:
            # Native manufacturer push/pull uses the WHOLE recipe inventory
            # index, not an index into just its fluid ingredients/products.
            name = "mInventoryAccessIndex"
            data = _set_property(
                data, name, Int(pipe_indices[header.name]), Tag(name, "IntProperty", 0).as_modern()
            )
        out.append((header, data))
    return tuple(out)


def _inventory_path(header: ObjectHeader, data: ObjectData, name: str) -> str:
    value = find(data.properties, name)
    if not isinstance(value, Object) or value.ref.is_null:
        raise TemplateError(f"{header.path} has no {name} to filter")
    return value.ref.path


def _set_filter(
    header: ObjectHeader, data: ObjectData, items: Sequence[str], registry: Registry
) -> ObjectData:
    """Rewrite every ``mAllowedItemDescriptors`` entry, keeping the slot count.

    Slot i allows ``items[i]`` while there is one, and every slot past the last
    allows :data:`ITEM_DESCRIPTOR_CLASS` -- which is what the game writes there,
    not what the template happened to be carrying (see :func:`apply_recipe`).
    """
    current = find(data.properties, ALLOWED_ITEMS)
    if not isinstance(current, Array):
        raise TemplateError(f"{header.path} has no {ALLOWED_ITEMS} array")
    if len(items) > len(current.items):
        raise TemplateError(
            f"{header.path} has {len(current.items)} inventory slots, the recipe needs {len(items)}"
        )
    wildcard = Object(ObjectRef("", ITEM_DESCRIPTOR_CLASS))
    filled: tuple[Value, ...] = tuple(Object(_item_ref(registry, item)) for item in items)
    spare = (wildcard,) * (len(current.items) - len(items))
    return _set_property(data, ALLOWED_ITEMS, replace(current, items=filled + spare))


def assemble(
    objects: Sequence[tuple[ObjectHeader, ObjectData]],
    dimensions: tuple[int, int, int],
    registry: Registry,
    *,
    build_version: int,
    version_data: SaveObjectVersionData | None,
    save_version: int = DEFAULT_SAVE_VERSION,
) -> Blueprint:
    """Put objects into a blueprint, with the header the game expects.

    ``cost`` is what the contents would take out of the player's inventory: each
    actor's ``mBuiltWithRecipe`` costed through the registry, once per cost
    segment of the buildable (see :func:`_segments`). ``recipes`` is the
    distinct build recipes in first-seen order. The objects come out actors
    first and components after, in the order they were handed in, which is how
    47 of the 49 corpus fixtures are written.
    """
    actors = [(h, d) for h, d in objects if h.kind == ACTOR]
    components = [(h, d) for h, d in objects if h.kind != ACTOR]
    cost: dict[str, int] = {}
    recipes: dict[str, ObjectRef] = {}
    for h, d in actors:
        ref = _recipe_ref(h, d)
        recipes.setdefault(ref.name, ref)
        recipe = registry.recipes.get(ref.name)
        if recipe is None:
            raise TemplateError(f"{h.path}: the registry has no recipe {ref.name}")
        count = _segments(h, d, registry)
        for item, amount in recipe.ingredients:
            cost[item] = cost.get(item, 0) + amount * count
    header = BlueprintHeader(
        header_version=BLUEPRINT_HEADER_VERSION,
        save_version=save_version,
        build_version=build_version,
        dimensions=dimensions,
        cost=tuple(ItemAmount(_item_ref(registry, name), amount) for name, amount in cost.items()),
        recipes=tuple(recipes.values()),
        version_data=version_data,
    )
    return Blueprint(header, tuple(actors) + tuple(components))


def _item_ref(registry: Registry, item: str) -> ObjectRef:
    """How the game names one item descriptor: its asset path, with no level."""
    try:
        return ObjectRef("", registry.item_paths[item])
    except KeyError:
        raise TemplateError(f"the registry has no asset path for the item {item}") from None


def _recipe_ref(h: ObjectHeader, d: ObjectData) -> ObjectRef:
    value = find(d.properties, BUILT_WITH_RECIPE)
    if not isinstance(value, Object) or value.ref.is_null:
        raise TemplateError(f"{h.path}: no {BUILT_WITH_RECIPE} to cost the actor with")
    return value.ref


def _stored(transform: Transform) -> Transform:
    """``transform`` at the width the object table holds one.

    ``objects.write_toc`` writes all ten numbers with ``Writer.f32``, so a
    stamped actor whose transform carries anything finer is claiming a rotation
    or a position the file cannot hold -- and a blueprint assembled in this
    process would then not equal the one read back out of the file it was
    written to.  A caller's ``Pose`` already rounds its own translation and yaw;
    what it cannot round is the QUATERNION that yaw becomes, and a quarter turn
    is where that shows: ``cos(45 deg)`` is 0.7071067811865476 here and
    0.7071067690849304 in the file.
    """
    return Transform(
        cast(
            "tuple[float, float, float, float]",
            tuple(_f32(part) for part in transform.rotation),
        ),
        cast("tuple[float, float, float]", tuple(_f32(part) for part in transform.translation)),
        cast("tuple[float, float, float]", tuple(_f32(part) for part in transform.scale)),
    )


def _f32(value: float) -> float:
    """``value`` as the nearest IEEE-754 single, which is the width the game works in.

    Every float in the ``belt.cost`` arithmetic is a 32-bit one -- ``divss``,
    ``addss``, ``cvtss2si`` -- so a sum Python carries at 64 bits can sit on the
    far side of a tie from the number the game actually rounds. ``array("f")``
    is the round trip; no dependency and no packing format to get wrong.
    """
    return array("f", (value,))[0]


def _round_to_int(value: float) -> int:
    """``FMath::RoundToInt``, as the shipped binary computes it.

    UE's SSE form, quoted in the ``belt.cost`` rule at ``0x4a6bc2``..``0x4a6bd2``:
    double the value, add a half, convert with the round-to-nearest-even the
    hardware is in, and shift the result right by one.

    Halving an even result of that is a half rounded **towards positive
    infinity**, not away from zero and not the half-to-even Python's own
    ``round`` does: 1.5 goes to 2 and -1.5 goes to -1, because ``-1.5`` doubled
    plus a half is ``-2.5``, which the hardware's round-to-nearest-even makes
    ``-2``, and ``-2 >> 1`` is ``-1``. (Every length this module costs is
    positive, so the negative half only matters to whoever reads this next.)

    Each step is taken at ``float`` width for the same reason the game's is:
    a tie in single precision is not always a tie in double.
    """
    single = _f32(value)
    return round(_f32(_f32(single + single) + 0.5)) >> 1


def _segments(header: ObjectHeader, d: ObjectData, registry: Registry) -> int:
    """How many units of its build recipe this actor costs.

    One, unless the registry says this class is costed by length: a conveyor is
    charged its recipe once per ``length_per_cost_cm`` of run, which is the
    mark's own mesh out of the game's Docs.json. The arithmetic is
    ``AFGBuildable::GetCostMultiplierForLength``'s, quoted in the ``belt.cost``
    rule -- ``max(1, RoundToInt(length / segment))``, with a segment of 1e-4 or
    less meaning "not costed by length" -- so a *round*, not a ceiling: 300 cm
    of Mk1 belt costs two iron plates and 299 cm costs one.

    Spline lengths use the engine's Hermite arc-length quadrature, not chords.
    Variable beams carry their centimetre length in ``mLength``.

    The divide is taken at ``float`` width because ``0x4a6bb9`` is a ``divss``:
    see :func:`_f32`.
    """
    buildable = registry.buildables.get(header.class_name)
    segment = None if buildable is None else buildable.length_per_cost_cm
    if segment is None or segment <= 1e-4:
        return 1
    length_value = find(d.properties, "mLength")
    if buildable is not None and buildable.native_class == "FGBuildableBeam":
        if not isinstance(length_value, Float):
            raise TemplateError(f"{header.name} has no beam length")
        # AFGBuildableBeam::GetDismantleRefundReturnsMultiplier 0x687110:
        # subtract 10cm, divide at float width, then FMath's ceil conversion.
        scaled = _f32(_f32(length_value.v - 10.0) / _f32(segment))
        return max(1, -(round(_f32(-0.5 - _f32(scaled + scaled))) >> 1))
    else:
        # Local import: splines reuses this module's native straight builder.
        from flab2bp.sfy.layout.splines import spline_length
        from flab2bp.sfy.query import spline_points

        points = spline_points(d)
        if len(points) < 2:
            return 1
        length = spline_length(
            tuple(((p.x, p.y, p.z), (a.x, a.y, a.z), (b.x, b.y, b.z)) for p, a, b in points)
        )
    return max(1, _round_to_int(_f32(_f32(length) / _f32(segment))))


def _set_property(d: ObjectData, name: str, value: Value, tag: Tag | None = None) -> ObjectData:
    """``d`` with the property called ``name`` carrying ``value``.

    An existing property keeps its own tag -- a tag the game wrote, with the
    type tree, flags and package it wrote -- and only its value changes. A
    property that is not there yet is appended with ``tag``, which the caller
    must supply for exactly that case.
    """
    for i, p in enumerate(d.properties):
        if p.tag.name == name:
            return replace(
                d, properties=d.properties[:i] + (Property(p.tag, value),) + d.properties[i + 1 :]
            )
    if tag is None:
        raise TemplateError(f"this object has no {name} and no tag was given to author one")
    return replace(d, properties=(*d.properties, Property(tag, value)))


def _instance_properties(props: PropertyList, old_path: str, new_path: str) -> PropertyList:
    """The template's properties, with the source blueprint edited out of them."""
    out = []
    for p in props:
        value = _map_value(p.value, old_path, new_path)
        if p.tag.name == SPLINE_DATA and isinstance(value, Array):
            value = replace(value, items=())
        elif p.tag.name == "mPipeNetworkID":
            # FGPipeConnectionComponent::PostSerializedFromBlueprint sets INDEX_NONE.
            value = Int(-1)
        elif p.tag.name == "mSnappedPassthroughs":
            value = Array("ObjectProperty", None, (Object(ObjectRef.NULL), Object(ObjectRef.NULL)))
        out.append(Property(p.tag, value))
    return tuple(out)


def _map_value(value: Value, old_path: str, new_path: str) -> Value:
    """Rewrite the references in one value for the new actor.

    A reference into the copied actor (its own inventories, power info and
    connection components) is moved to the new actor's path. A reference to
    anything else in the source blueprint's level -- the machine at the far end
    of a belt, the power lines on a pole -- names an object the new blueprint
    does not have, so it is nulled, and dropped outright when it is an element
    of an array, where a null would claim a link that is not there. References
    with no level are asset paths (recipes, item descriptors) and are untouched.
    """
    if isinstance(value, Object):
        ref, dangling = _map_ref(value.ref, old_path, new_path)
        return Object(ObjectRef.NULL) if dangling else Object(ref)
    if isinstance(value, Array):
        items: list[Value] = []
        for item in value.items:
            if isinstance(item, Object):
                ref, dangling = _map_ref(item.ref, old_path, new_path)
                if dangling:
                    continue
                items.append(Object(ref))
            else:
                items.append(_map_value(item, old_path, new_path))
        return replace(value, items=tuple(items))
    if isinstance(value, Struct):
        return replace(value, fields=_instance_properties(value.fields, old_path, new_path))
    return value


def _map_ref(ref: ObjectRef, old_path: str, new_path: str) -> tuple[ObjectRef, bool]:
    """``(reference, is dangling)`` for one reference under the copied actor."""
    if ref.is_null or ref.level == "":
        return ref, False
    if ref.path == old_path:
        return replace(ref, path=new_path), False
    if ref.path.startswith(old_path + "."):
        return replace(ref, path=new_path + ref.path[len(old_path) :]), False
    return ObjectRef.NULL, True
