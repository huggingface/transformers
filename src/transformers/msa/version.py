# Copyright 2025 The HuggingFace Team. All rights reserved.
"""
MSA spec versioning.

`msa_version` is not decoration: it declares which revision of the Block
contract set a model was authored against, and the loader enforces it.

Rules (ONNX-opset / ARM-ISA style)
----------------------------------
  major  breaking. A block contract changed shape or semantics, or a
         capability was removed. A reader for major N MUST refuse a model
         declaring a different major.
  minor  additive. New optional block contracts, new optional kwargs, new
         `overrides` keys. A model declaring minor M runs on any reader whose
         minor is >= M within the same major.
  patch  editorial only (docs, descriptions). Never affects execution.

  declared.minor > reader.minor   -> reject: this model needs a newer reader.
  declared.major != reader.major  -> reject: incompatible contract set.
  declared.major == reader.major  -> accept; emit warnings for anything
                                     deprecated in that range.

Deprecation follows the same lifecycle as an ISA feature:

  deprecated_in  first version where the field still works but warns
  removed_in     first version where the field is gone (must be > reader)

A field that is `removed_in <= reader version` is an error. A field that is
`deprecated_in <= reader version < removed_in` is a warning that names the
removal version, so authors get one full minor cycle of notice.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

# The spec revision this checkout of transformers implements.
MSA_SPEC_VERSION = "1.1"

# Every declared version a reader in this checkout will execute. A version in
# this set but below MSA_SPEC_VERSION is accepted for backwards compatibility;
# one above it is rejected as "needs a newer reader".
SUPPORTED_MSA_VERSIONS: frozenset[str] = frozenset({"1.0", "1.1"})

# MAJOR.MINOR[.PATCH][-pre] where pre is a1 / b2 / rc1 / dev0 (PEP 440 style).
_VERSION_RE = re.compile(
    r"^(?P<major>\d+)\.(?P<minor>\d+)"
    r"(?:\.(?P<patch>\d+))?"
    r"(?:[-.]?(?P<pre>(?:a|b|rc|dev)\.?\d*))?$"
)


@dataclass(frozen=True, order=True)
class SpecVersion:
    major: int
    minor: int = 0
    patch: int = 0
    # Prerelease tag (a1, b2, rc1, dev0). Excluded from ordering: a prerelease
    # of 1.1 addresses the same contract set as 1.1, so compatibility is decided
    # on (major, minor) alone and the tag only produces a stability warning.
    pre: "str | None" = field(default=None, compare=False)

    @classmethod
    def parse(cls, raw: "str | SpecVersion | None") -> "SpecVersion":
        if isinstance(raw, cls):
            return raw
        if raw is None:
            raise ValueError("Missing `msa_version` — declare the spec revision this model targets")
        if not isinstance(raw, str):
            raise ValueError(f"`msa_version` must be a string like '1.1', got {type(raw).__name__}")
        match = _VERSION_RE.match(raw.strip())
        if match is None:
            raise ValueError(
                f"Invalid `msa_version` {raw!r} — expected MAJOR.MINOR[.PATCH] "
                f"with an optional prerelease tag (a1 / b2 / rc1 / dev0)"
            )
        return cls(
            int(match.group("major")),
            int(match.group("minor")),
            int(match.group("patch") or 0),
            match.group("pre") or None,
        )

    @property
    def is_prerelease(self) -> bool:
        return self.pre is not None

    def __str__(self) -> str:
        base = f"{self.major}.{self.minor}.{self.patch}"
        return f"{base}-{self.pre}" if self.pre else base


READER_VERSION = SpecVersion.parse(MSA_SPEC_VERSION)


@dataclass(frozen=True)
class Deprecation:
    """One deprecated contract field, with the versions that bracket its life."""

    name: str
    deprecated_in: str
    removed_in: str
    replacement: str | None = None

    def describe(self) -> str:
        tail = f" — use {self.replacement!r} instead" if self.replacement else ""
        return f"'{self.name}' is deprecated since {self.deprecated_in}, removed in {self.removed_in}{tail}"


# Fields that are on their way out. Kept deliberately short: this is a list of
# real migrations, not a place to pre-announce speculation.
DEPRECATIONS: tuple[Deprecation, ...] = (
    Deprecation(
        name="forward",
        deprecated_in="1.1",
        removed_in="2.0",
        replacement="the block contract registry (declare a contract, not a signature)",
    ),
    Deprecation(
        name="base",
        deprecated_in="1.1",
        removed_in="2.0",
        replacement="`class` only — a block that inherits nothing declares nn.Module explicitly",
    ),
)

_DEPRECATED_FIELDS = frozenset(d.name for d in DEPRECATIONS)


def check_version(
    declared: "str | SpecVersion | None",
    reader: "str | SpecVersion" = READER_VERSION,
) -> tuple[SpecVersion | None, list[str], list[str]]:
    """
    Validate a declared spec version against this reader.

    Returns ``(declared_version, errors, warnings)``. ``Errors`` are fatal:
    the model must not be executed. ``Warnings`` are deprecation notices.
    """
    reader = SpecVersion.parse(str(reader))
    try:
        declared = SpecVersion.parse(declared)
    except ValueError as exc:
        return None, [str(exc)], []

    errors: list[str] = []
    warnings: list[str] = []

    if declared.major != reader.major:
        errors.append(
            f"msa_version {declared} is incompatible with this reader ({reader}): "
            f"major version mismatch. The Block contract set changed shape across a "
            f"major release, so a model authored for major {declared.major} cannot be "
            f"executed by a major {reader.major} reader."
        )
        return declared, errors, warnings

    if declared.minor > reader.minor:
        errors.append(
            f"msa_version {declared} needs a newer reader (this one implements {reader}). "
            f"Upgrade transformers."
        )
        return declared, errors, warnings

    if declared.is_prerelease:
        warnings.append(
            f"msa_version {declared} is a PRE-RELEASE spec revision. Accepted, but the "
            f"contract set may still change before {declared.major}.{declared.minor} "
            f"is final; pin a release version for published models."
        )

    if declared.minor < reader.minor:
        # Additive releases must stay executable by a newer reader, so this is
        # informational: it tells an author their model is behind the spec.
        warnings.append(
            f"msa_version {declared} is older than this reader ({reader}). "
            f"Accepted; consider re-declaring against {reader}."
        )

    return declared, errors, warnings


def check_fields(
    present_fields: Iterable[str],
    declared: "str | SpecVersion | None",
    reader: "str | SpecVersion" = READER_VERSION,
) -> tuple[list[str], list[str]]:
    """Report deprecated/removed contract fields that a model actually uses."""
    reader = SpecVersion.parse(str(reader))
    try:
        declared_version = SpecVersion.parse(declared)
    except ValueError:
        return [], []

    errors: list[str] = []
    warnings: list[str] = []
    present = set(present_fields)

    for deprecation in DEPRECATIONS:
        if deprecation.name not in present:
            continue
        removed_in = SpecVersion.parse(deprecation.removed_in)
        if removed_in <= reader:
            errors.append(deprecation.describe())
        else:
            warnings.append(deprecation.describe())

    return errors, warnings


def is_supported(declared: "str | SpecVersion") -> bool:
    """True when the declared version is in the reader's accepted set."""
    try:
        return str(SpecVersion.parse(declared)) in SUPPORTED_MSA_VERSIONS or (
            SpecVersion.parse(declared) == READER_VERSION
        )
    except ValueError:
        return False
