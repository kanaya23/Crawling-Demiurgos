"""Compatibility shim for the old slot manager import.

New code should construct ``demiurgos.slots.SlotManager`` with a Settings,
ManifestLoader, GpuSampler and an async probe function. The classes are
re-exported here so older integrations keep importing successfully.
"""

from __future__ import annotations

from demiurgos.slots import SlotError, SlotManager, SlotNotInstalled

__all__ = ["SlotError", "SlotManager", "SlotNotInstalled"]
