"""Pose features of the OpenANI generator.

A keyframe is 427 floats: 61 local positions and 61 local WXYZ quaternions, 30 fps (the packet layout
the Unity player already reads). A feature frame removes the world heading so the same motion looks the
same wherever the character stands:

    0:2   root planar velocity in the previous heading frame, m/s
    2     heading (yaw) rate, rad/s
    3     pelvis height, m
    4:370 61 rotations as the first two matrix columns (6D); the pelvis has its heading removed

Bone offsets are a property of the rig, not of the motion, and stay outside the features.
"""
import numpy as np
import torch
from scipy.spatial.transform import Rotation

FPS = 30
BONES = 61
DIM = 4 + 6 * BONES
PARENTS = (-1, 0, 1, 2, 3, 4, 5, 6, 7, 5, 9, 10, 11, 12, 13, 14, 12, 16, 17,
           12, 19, 20, 21, 12, 23, 24, 25, 12, 27, 28, 29, 5, 31, 32, 33, 34, 35,
           36, 34, 38, 39, 34, 41, 42, 43, 34, 45, 46, 47, 34, 49, 50, 51, 0, 53,
           54, 55, 0, 57, 58, 59)
LEFT_ARM, RIGHT_ARM = (9, 10, 11, 12), (31, 32, 33, 34)
LEFT_FINGERS, RIGHT_FINGERS = tuple(range(13, 31)), tuple(range(35, 53))
HANDS = (12, 34)
FEET = (56, 60)


def _heading(pelvis):
    forward = pelvis.apply([0, 0, 1])
    yaw = np.arctan2(forward[:, 0], forward[:, 2])
    return Rotation.from_rotvec(np.stack((np.zeros_like(yaw), yaw, np.zeros_like(yaw)), 1)), yaw


def encode(frames):
    """[T,427] keyframes -> ([T,DIM] features, [61,3] rig offsets, start root xz, start yaw)."""
    frames = np.asarray(frames, np.float64)
    count = len(frames)
    positions = frames[:, :183].reshape(count, BONES, 3)
    quats = frames[:, 183:].reshape(count, BONES, 4)
    pelvis = Rotation.from_quat(quats[:, 0], scalar_first=True)
    heading, yaw = _heading(pelvis)
    local = Rotation.from_quat(quats.reshape(-1, 4), scalar_first=True).as_matrix().reshape(count, BONES, 3, 3)
    local[:, 0] = (heading.inv() * pelvis).as_matrix()
    features = np.zeros((count, DIM), np.float32)
    if count > 1:
        step = np.diff(positions[:, 0], axis=0) * FPS
        planar = heading[:-1].inv().apply(step * [1, 0, 1])
        features[1:, 0], features[1:, 1] = planar[:, 0], planar[:, 2]
        turn = np.diff(np.unwrap(yaw)) * FPS
        features[1:, 2] = turn
        features[0, :3] = features[1, :3]
    features[:, 3] = positions[:, 0, 1]
    features[:, 4:] = local[:, :, :, :2].transpose(0, 1, 3, 2).reshape(count, 6 * BONES)
    return features, positions[0].astype(np.float32), positions[0, 0, [0, 2]].astype(np.float32), float(yaw[0])


def decode(features, offsets, root_xz=(0.0, 0.0), yaw=0.0):
    """[T,DIM] features -> [T,427] keyframes, integrating the root from (root_xz, yaw)."""
    features = np.asarray(features, np.float64)
    count = len(features)
    matrices = rotation_matrices(torch.from_numpy(features[:, 4:].reshape(count, BONES, 6))).numpy()
    frames = np.empty((count, 427), np.float32)
    position = np.array([root_xz[0], 0.0, root_xz[1]])
    for index in range(count):
        heading = Rotation.from_rotvec([0, yaw, 0])
        if index:
            position += heading.apply([features[index, 0] / FPS, 0, features[index, 1] / FPS])
            yaw += features[index, 2] / FPS
            heading = Rotation.from_rotvec([0, yaw, 0])
        pose = np.array(offsets, np.float64)
        pose[0] = [position[0], features[index, 3], position[2]]
        rotations = Rotation.from_matrix(matrices[index])
        quats = rotations.as_quat(scalar_first=True)
        quats[0] = (heading * rotations[0]).as_quat(scalar_first=True)
        frames[index, :183] = pose.ravel()
        frames[index, 183:] = quats.ravel()
    return frames


def rotation_matrices(six):
    """[...,6] -> [...,3,3] by Gram-Schmidt; differentiable."""
    first = torch.nn.functional.normalize(six[..., :3], dim=-1)
    second = six[..., 3:] - (first * six[..., 3:]).sum(-1, keepdim=True) * first
    second = torch.nn.functional.normalize(second, dim=-1)
    return torch.stack((first, second, torch.cross(first, second, dim=-1)), dim=-1)


def joint_positions(features, offsets):
    """Differentiable forward kinematics in the heading frame: [...,DIM] -> [...,61,3], pelvis at (0,h,0)."""
    shape = features.shape[:-1]
    local = rotation_matrices(features[..., 4:].reshape(*shape, BONES, 6))
    world_rotation, world_position = [], []
    for bone, parent in enumerate(PARENTS):  # every parent index precedes its children
        if parent < 0:
            zero = torch.zeros_like(features[..., 3])
            world_position.append(torch.stack((zero, features[..., 3], zero), -1))
            world_rotation.append(local[..., bone, :, :])
        else:
            world_position.append(world_position[parent] + (world_rotation[parent] @ offsets[bone, :, None]).squeeze(-1))
            world_rotation.append(world_rotation[parent] @ local[..., bone, :, :])
    return torch.stack(world_position, -2)
