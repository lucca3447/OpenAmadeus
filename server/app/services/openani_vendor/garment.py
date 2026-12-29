"""The garment the arms have to stay out of.

The Unity player measures the worn skirt or dress as a profile: 18 height bands of 4 cm from 0.64 m below the hips,
each with the cloth's bounds in the frame of the hips (x across the shoulders, y up, z forward):
x min, x max, z min, z max and four diagonal maxima. The generator is told this profile, and training charges every
arm point that ends up inside it, so the arms learn to pass around the cloth they are told about.
The test is the one the player itself uses (ClothMotion.Gap).
"""
from pathlib import Path

import numpy as np
import torch

BANDS, BOTTOM, STEP, DIAG = 18, -0.64, 0.04, 0.70710678
WIDTH = BANDS * 9           # what the generator is told: per band, whether cloth is there and its 8 bounds
MARGIN = 0.012              # metres of air the arm should keep
SOURCE = Path(__file__).resolve().parent.parent / "garments"
# Per side (0 = left): elbow, wrist and finger joints.
POINTS = [list(range(11, 31)), list(range(33, 53))]


def read(path):
    """profile.bin of the player -> [18,8] float32; a band without cloth has x min > x max."""
    return np.fromfile(path, "<f4").reshape(BANDS, 8).copy()


def bank(source=SOURCE):
    """Every measured profile that has cloth in it: [N,18,8]."""
    profiles = [read(path) for path in sorted(Path(source).glob("*.bin"))]
    return torch.from_numpy(np.stack([p for p in profiles if (p[:, 1] >= p[:, 0]).any()]))


def none(count=1, device="cpu"):
    """Profiles of an outfit with no skirt."""
    empty = torch.tensor([10.0, -10.0, 10.0, -10.0, -10.0, -10.0, -10.0, -10.0], device=device)
    return empty.expand(count, BANDS, 8).clone()


def describe(profiles):
    """[B,18,8] -> [B,WIDTH] for the generator: presence per band and the bounds (zero where there is no cloth)."""
    present = (profiles[..., 1] >= profiles[..., 0]).float()
    return torch.cat((present, (profiles * present[..., None] * 3).flatten(1)), 1)


def varied(profiles, count, generator=None, bare=0.35):
    """`count` training profiles: measured ones made wider or narrower and shorter, and some outfits with no skirt."""
    device = profiles.device
    pick = torch.randint(len(profiles), (count,), device=device, generator=generator)
    out = profiles[pick].clone()
    present = out[..., 1] >= out[..., 0]
    scale = 0.85 + 0.4 * torch.rand(count, 1, 1, device=device, generator=generator)
    out = torch.where(present[..., None], out * scale, out)
    # A shorter hem: the lowest bands with cloth are emptied.
    lowest = torch.argmax(present.int(), 1)
    cut = lowest + torch.randint(0, 5, (count,), device=device, generator=generator)
    short = torch.arange(BANDS, device=device)[None] < cut[:, None]
    naked = torch.rand(count, device=device, generator=generator) < bare
    return torch.where((short | naked[:, None])[..., None], none(count, device), out)


def arm_points(positions):
    """Joint positions [...,61,3] of the generator's skeleton (y up) -> arm points in the garment frame [...,2,P,3]."""
    across = positions[..., 32, :] - positions[..., 10, :]
    across = torch.nn.functional.normalize(across * across.new_tensor([1.0, 0.0, 1.0]), dim=-1)
    # The way the character faces. The keyframes are mirrored against the Unity scene, so this is up x across here
    # where the player writes across x up; verified on reference takes: the toes point along it.
    front = torch.stack((across[..., 2], torch.zeros_like(across[..., 0]), -across[..., 0]), -1)
    sides = []
    for joints in POINTS:
        points = positions[..., joints, :]
        middle = 0.5 * (points[..., :1, :] + points[..., 1:2, :])  # the forearm between elbow and wrist
        relative = torch.cat((points, middle), -2) - positions[..., None, 0, :]
        sides.append(torch.stack(((relative * across[..., None, :]).sum(-1), relative[..., 1],
                                  (relative * front[..., None, :]).sum(-1)), -1))
    return torch.stack(sides, -3)


def _bands(points, profiles):
    """Per band: how far a point is outside the cloth's outline seen from above (negative inside), and how far
    outside the band's height. points [B,T,2,P,3], profiles [B,18,8] -> two [B,T,2,P,18]."""
    box = profiles[:, None, None, None]                            # [B,1,1,1,18,8]
    x, y, z = (points[..., None, index] for index in range(3))     # [B,T,2,P,1]
    level = BOTTOM + STEP * torch.arange(BANDS, device=points.device)
    side = torch.arange(2, device=points.device).view(1, 1, 2, 1, 1)
    sign = (2 * side - 1).float()
    outline = torch.maximum(torch.maximum(box[..., 2] - z, z - box[..., 3]), torch.where(side == 0, box[..., 0] - x, x - box[..., 1]))
    for k in range(2):
        left, right = box[..., 4 + 2 + k], box[..., 4 + k]         # column 4 + (1 - side) * 2 + k
        outline = torch.maximum(outline, (sign * x + (1 - 2 * k) * z) * DIAG - torch.where(side == 0, left, right))
    empty = (profiles[..., 1] < profiles[..., 0])[:, None, None, None]
    return torch.where(empty, torch.ones_like(outline), outline), torch.maximum(level - y, y - level - STEP)


def gap(points, profiles):
    """The player's own test (ClothMotion.Gap): negative when an arm point is inside the cloth volume. [B,T,2,P]."""
    outline, height = _bands(points, profiles)
    return torch.maximum(outline, height).amin(-1)


def depth(positions, profiles):
    """How far the deepest arm point of each side is inside the cloth's outline, plus the air it should keep:
    [B,T,2] metres. Measured sideways, so the way out is around the cloth and not up or down through it."""
    outline, height = _bands(arm_points(positions), profiles)
    level = (height < 0.01).float()  # the band the point is in, and a centimetre into its neighbours
    return (torch.relu(MARGIN - outline) * level).amax((-1, -2))
