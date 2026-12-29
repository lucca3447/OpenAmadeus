"""Root-tethering utilities for continuous OpenANI-1 motion generation."""
import numpy as np
from scipy.spatial.transform import Rotation

FREE_RADIUS, FREE_YAW = 0.08, np.radians(10)
PULL, TURN = 0.015, 0.02
SETTLE = 45


def leash(frames, final):
    """Keep [T,427] keyframes near the origin and the camera heading; edits and returns them."""
    place = frames[:, [0, 2]].astype(np.float64)
    pelvis = Rotation.from_quat(frames[:, 183:187], scalar_first=True)
    forward = pelvis.apply([0, 0, 1])
    heading = np.unwrap(np.arctan2(forward[:, 0], forward[:, 2]))
    heading += (heading[0] + np.pi) % (2 * np.pi) - np.pi - heading[0]
    spot, turn = place[0].copy(), 0.0
    spots, turns = [spot.copy()], [0.0]
    for index in range(1, len(frames)):
        step = place[index] - place[index - 1]
        cos, sin = np.cos(turn), np.sin(turn)
        spot = spot + (step[0] * cos + step[1] * sin, -step[0] * sin + step[1] * cos)
        away = np.linalg.norm(spot)
        if away > FREE_RADIUS:
            spot -= PULL * (away - FREE_RADIUS) * spot / away
        now = heading[index] + turn
        if abs(now) > FREE_YAW:
            turn -= TURN * np.sign(now) * (abs(now) - FREE_YAW)
        spots.append(spot.copy()), turns.append(turn)
    spots, turns = np.array(spots), np.array(turns)
    if final:
        count = min(SETTLE, len(frames))
        part = np.arange(1, count + 1) / count
        home = part * part * (3 - 2 * part)
        spots[-count:] *= (1 - home)[:, None]
        turns[-count:] = (heading[-count:] + turns[-count:]) * (1 - home) - heading[-count:]
    frames[:, 0], frames[:, 2] = spots[:, 0], spots[:, 1]
    turned = Rotation.from_rotvec(np.stack((np.zeros(len(frames)), turns, np.zeros(len(frames))), 1)) * pelvis
    frames[:, 183:187] = turned.as_quat(scalar_first=True)
    return frames


def tether(frames, goal, radius=0.8, free_yaw=np.radians(35)):
    """Keep continuous motion within `radius` metres and `free_yaw` radians of `goal` (x, z, yaw)."""
    place = frames[:, [0, 2]].astype(np.float64)
    pelvis = Rotation.from_quat(frames[:, 183:187], scalar_first=True)
    forward = pelvis.apply([0, 0, 1])
    heading = np.unwrap(np.arctan2(forward[:, 0], forward[:, 2]))
    home = np.array(goal[:2], np.float64)
    spot, turn = place[0].copy(), 0.0
    spots, turns = [spot.copy()], [0.0]
    for index in range(1, len(frames)):
        step = place[index] - place[index - 1]
        cos, sin = np.cos(turn), np.sin(turn)
        spot = spot + (step[0] * cos + step[1] * sin, -step[0] * sin + step[1] * cos)
        away = spot - home
        distance = np.linalg.norm(away)
        if distance > radius:
            spot -= PULL * (distance - radius) * away / distance
        off = np.arctan2(np.sin(heading[index] + turn - goal[2]), np.cos(heading[index] + turn - goal[2]))
        if abs(off) > free_yaw:
            turn -= TURN * np.sign(off) * (abs(off) - free_yaw)
        spots.append(spot.copy()), turns.append(turn)
    spots, turns = np.array(spots), np.array(turns)
    frames[:, 0], frames[:, 2] = spots[:, 0], spots[:, 1]
    turned = Rotation.from_rotvec(np.stack((np.zeros(len(frames)), turns, np.zeros(len(frames))), 1)) * pelvis
    frames[:, 183:187] = turned.as_quat(scalar_first=True)
    return frames
