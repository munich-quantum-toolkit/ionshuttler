# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Segment boundaries for segment-graph architectures.

The hardware model and the transport actions both use segment endpoints. This
module depends on neither of them, so both can import it at the top level.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .._json_utils import require_mapping, require_str


@dataclass(frozen=True, order=True)
class SegmentEndpoint:
    """Identify one stable segment boundary."""

    segment_id: str
    orientation: Literal["start", "end"]

    def __post_init__(self) -> None:
        """Validate the segment identity and endpoint orientation.

        Raises:
            ValueError: If the orientation is not ``"start"`` or ``"end"``.
        """
        require_identifier(self.segment_id, "segment_id")
        if self.orientation not in {"start", "end"}:
            msg = "orientation must be 'start' or 'end'"
            raise ValueError(msg)

    def to_dict(self) -> dict[str, str]:
        """Return JSON-compatible endpoint data."""
        return {"segment_id": self.segment_id, "orientation": self.orientation}

    @classmethod
    def from_dict(cls, data: object) -> SegmentEndpoint:
        """Restore an endpoint from serialized data.

        Returns:
            The restored endpoint.

        Raises:
            ValueError: If the serialized endpoint is invalid.
        """
        mapping = require_mapping(data, "segment endpoint")
        orientation = require_str(mapping, "orientation")
        if orientation not in {"start", "end"}:
            msg = "endpoint orientation must be 'start' or 'end'"
            raise ValueError(msg)
        return cls(require_str(mapping, "segment_id"), orientation)


def require_identifier(value: object, label: str) -> None:
    """Check that a hardware identity is a non-empty string.

    Raises:
        TypeError: If the identity is not a string.
        ValueError: If the identity is empty.
    """
    if not isinstance(value, str):
        msg = f"{label} must be a string"
        raise TypeError(msg)
    if not value:
        msg = f"{label} must be non-empty"
        raise ValueError(msg)


__all__ = ["SegmentEndpoint"]
