#!/usr/bin/env python3
"""Computes 3D placement coordinates for a stacked cup pyramid."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PyramidSlot:
    cup_index: int
    tier: int
    slot: int
    x: float
    y: float
    bottom_z: float


class PyramidPlanner:
    def __init__(
        self,
        center_x: float,
        center_y: float,
        table_z: float,
        cup_height: float,
        cup_top_radius: float,
        spacing_factor: float = 2.35,
    ):
        self.center_x = float(center_x)
        self.center_y = float(center_y)
        self.table_z = float(table_z)
        self.cup_height = float(cup_height)
        self.cup_top_radius = float(cup_top_radius)
        self.spacing_factor = float(spacing_factor)

    def build_slots(self, num_cups: int = 6) -> list[PyramidSlot]:
        pitch = (2.0 * self.cup_top_radius) * (self.spacing_factor / 2.0)

        if num_cups <= 3:
            tiers = [(1, [-0.5 * pitch * (i - (num_cups - 1) / 2.0) for i in range(num_cups)])]
        elif num_cups <= 6:
            tiers = [
                (1, [-pitch, 0.0, pitch]),
                (2, [-0.5 * pitch, 0.5 * pitch]),
                (3, [0.0]),
            ]
        else:
            tiers = [
                (1, [-1.5 * pitch, -0.5 * pitch, 0.5 * pitch, 1.5 * pitch]),
                (2, [-pitch, 0.0, pitch]),
                (3, [-0.5 * pitch, 0.5 * pitch]),
                (4, [0.0]),
            ]

        slots: list[PyramidSlot] = []
        idx = 1
        for tier_num, offsets_y in tiers:
            z_bot = self.table_z + (tier_num - 1) * self.cup_height
            for slot_num, dy in enumerate(offsets_y):
                if idx > num_cups:
                    break
                slots.append(
                    PyramidSlot(
                        cup_index=idx,
                        tier=tier_num,
                        slot=slot_num,
                        x=self.center_x,
                        y=self.center_y + dy,
                        bottom_z=z_bot,
                    )
                )
                idx += 1
        return slots