# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Patch-aligned image crops for ERNIE-5.5-Flash."""

import math
from dataclasses import dataclass

from PIL import Image

IMAGE_CROP_MAX_AREA = 512 * 512


@dataclass(frozen=True)
class ImageCropPlan:
    resized_size: tuple[int, int]
    grid: tuple[int, int]
    boxes: list[tuple[int, int, int, int]]


def _aspect_penalty(w: float, h: float) -> float:
    return abs(math.log(w / h))


def _align_crop_size(w: float, h: float, patch: int, max_area: int) -> tuple[int, int]:
    aw = max(patch, int(round(w / patch)) * patch)
    ah = max(patch, int(round(h / patch)) * patch)
    while aw * ah > max_area:
        if aw >= ah and aw > patch:
            aw -= patch
        elif ah > patch:
            ah -= patch
        else:
            break
    return aw, ah


def _search_grid(
    width: int,
    height: int,
    max_area: int,
    patch: int,
    max_log_ar: float,
    max_crops: int,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    lower_bound = max(1, math.ceil(width * height / max_area))
    for n in range(lower_bound, max_crops + 1):
        best, best_key = None, None
        for rows in range(1, n + 1):
            if n % rows:
                continue
            cols = n // rows
            if cols * patch > width or rows * patch > height:
                continue
            tw, th = _align_crop_size(width / cols, height / rows, patch, max_area)
            if tw * th > max_area:
                continue
            pen = _aspect_penalty(tw, th)
            if pen > max_log_ar:
                continue
            distort = abs(math.log(cols * tw / width)) + abs(
                math.log(rows * th / height)
            )
            key = (round(pen, 6), round(distort, 6), abs(rows - cols))
            if best_key is None or key < best_key:
                best_key, best = key, ((cols, rows), (tw, th))
        if best is not None:
            return best
    return None


def plan_image_crops(
    width: int,
    height: int,
    max_area: int = 728 * 728,
    patch_size: int = 14,
    max_aspect_ratio: float | None = None,
    min_ar_cap: float = 2.0,
    ar_tolerance: float = 1.05,
    max_crops: int = 16,
) -> ImageCropPlan:
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid size: {width}x{height}")
    if max_aspect_ratio is not None and max_aspect_ratio < 1:
        raise ValueError("max_aspect_ratio must be >= 1")

    if width * height <= max_area:
        tw, th = _align_crop_size(width, height, patch_size, max_area)
        return ImageCropPlan(
            resized_size=(tw, th),
            grid=(1, 1),
            boxes=[(0, 0, tw, th)],
        )

    src_ar = max(width / height, height / width)
    ar_cap = src_ar if max_aspect_ratio is None else max_aspect_ratio
    max_log_ar = math.log(max(1.0, min_ar_cap, ar_cap) * ar_tolerance)

    def _try(w: int, h: int):
        # Relax the aspect cap step by step rather than fail when patch
        # alignment rules out every candidate.
        for relax in (1.0, 1.5, 2.0, 3.0, 1e9):
            got = _search_grid(
                w, h, max_area, patch_size, max_log_ar * relax, max_crops
            )
            if got is not None:
                return got
        return None

    found = _try(width, height)
    if found is None:
        scale = math.sqrt(max_crops * max_area / float(width * height))
        for _ in range(40):
            w_eff = max(patch_size, int(width * scale))
            h_eff = max(patch_size, int(height * scale))
            found = _try(w_eff, h_eff)
            if found is not None:
                break
            scale *= 0.95
        if found is None:
            found = (
                (1, 1),
                _align_crop_size(width * scale, height * scale, patch_size, max_area),
            )

    (cols, rows), (tw, th) = found
    boxes = [
        (c * tw, r * th, (c + 1) * tw, (r + 1) * th)
        for r in range(rows)
        for c in range(cols)
    ]
    return ImageCropPlan(
        resized_size=(cols * tw, rows * th),
        grid=(cols, rows),
        boxes=boxes,
    )


def split_image(
    image: Image.Image,
    *,
    patch_size: int,
    max_crops: int,
    plan: ImageCropPlan | None = None,
) -> list[Image.Image]:
    plan = plan or plan_image_crops(
        image.width, image.height, IMAGE_CROP_MAX_AREA, patch_size, max_crops=max_crops
    )
    if image.size != plan.resized_size:
        image = image.resize(plan.resized_size, Image.Resampling.BICUBIC)
    return [image.crop(box) for box in plan.boxes]


GLOBAL_MAX_AREA = 768 * 768
GLOBAL_VIEW_AREA = 728 * 728


def patch_aligned_size(
    width: int, height: int, patch: int, area: int, *, rescale: bool = False
) -> tuple[int, int]:
    if rescale or width * height > area:
        width, height = (
            math.isqrt(area * width // height),
            math.isqrt(area * height // width),
        )
    return tuple(max(patch, edge // patch * patch) for edge in (width, height))


def plan_image_views(
    width: int, height: int, patch: int, max_crops: int, detail: str
) -> tuple[tuple[int, int], ImageCropPlan | None]:
    if detail not in ("low", "auto", "high"):
        raise ValueError(f"Unsupported ERNIE image detail {detail!r}")
    if detail == "low" or (detail == "auto" and width * height < GLOBAL_MAX_AREA):
        width, height = patch_aligned_size(
            width, height, patch, GLOBAL_MAX_AREA, rescale=detail == "low"
        )
        if width * height > GLOBAL_MAX_AREA:
            if width >= height:
                width = max(patch, GLOBAL_MAX_AREA // (height * patch) * patch)
            else:
                height = max(patch, GLOBAL_MAX_AREA // (width * patch) * patch)
        return (width, height), None
    global_size = patch_aligned_size(
        width, height, patch, GLOBAL_VIEW_AREA, rescale=detail == "high"
    )
    if detail == "high":
        area = max_crops * IMAGE_CROP_MAX_AREA
        width, height = (
            max(1, math.isqrt(area * width // height)),
            max(1, math.isqrt(area * height // width)),
        )
    return global_size, plan_image_crops(
        width, height, IMAGE_CROP_MAX_AREA, patch, max_crops=max_crops
    )
