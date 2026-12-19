"""Small, dependency-light matrix helpers for the demo scene."""

from __future__ import annotations

from math import cos, sin, tan
from typing import Iterable

import numpy as np
from numpy.typing import NDArray

FloatMatrix = NDArray[np.float32]


def normalize(vector: Iterable[float]) -> NDArray[np.float64]:
    """Return a normalized 3D vector, rejecting a zero-length input."""
    value = np.asarray(tuple(vector), dtype=np.float64)
    length = float(np.linalg.norm(value))
    if length <= 1e-12:
        raise ValueError("Cannot normalize a zero-length vector.")
    return value / length


def rotation_matrix_xyz(
    rotation_x: float,
    rotation_y: float,
    rotation_z: float,
) -> FloatMatrix:
    """Compose X, Y, then Z rotations into a column-vector model matrix."""
    cx, sx = cos(rotation_x), sin(rotation_x)
    cy, sy = cos(rotation_y), sin(rotation_y)
    cz, sz = cos(rotation_z), sin(rotation_z)

    rotate_x = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, cx, -sx, 0.0],
            [0.0, sx, cx, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    rotate_y = np.array(
        [
            [cy, 0.0, sy, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-sy, 0.0, cy, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    rotate_z = np.array(
        [
            [cz, -sz, 0.0, 0.0],
            [sz, cz, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return (rotate_z @ rotate_y @ rotate_x).astype(np.float32)


def look_at(
    eye: Iterable[float],
    target: Iterable[float],
    up: Iterable[float] = (0.0, 1.0, 0.0),
) -> FloatMatrix:
    """Build a right-handed view matrix looking down its local negative Z axis."""
    eye_vector = np.asarray(tuple(eye), dtype=np.float64)
    target_vector = np.asarray(tuple(target), dtype=np.float64)
    forward = normalize(target_vector - eye_vector)
    right = normalize(np.cross(forward, np.asarray(tuple(up), dtype=np.float64)))
    corrected_up = np.cross(right, forward)

    result = np.eye(4, dtype=np.float32)
    result[0, :3] = right
    result[1, :3] = corrected_up
    result[2, :3] = -forward
    result[0, 3] = -float(np.dot(right, eye_vector))
    result[1, 3] = -float(np.dot(corrected_up, eye_vector))
    result[2, 3] = float(np.dot(forward, eye_vector))
    return result


def perspective(
    vertical_fov_radians: float,
    aspect_ratio: float,
    near_plane: float,
    far_plane: float,
) -> FloatMatrix:
    """Build a right-handed perspective matrix with WebGPU's 0..1 depth range."""
    if not 0.0 < vertical_fov_radians < np.pi:
        raise ValueError("Vertical field of view must be between 0 and pi radians.")
    if aspect_ratio <= 0.0:
        raise ValueError("Aspect ratio must be positive.")
    if near_plane <= 0.0 or far_plane <= near_plane:
        raise ValueError("Clip distances must satisfy 0 < near < far.")

    focal = 1.0 / tan(vertical_fov_radians * 0.5)
    result = np.zeros((4, 4), dtype=np.float32)
    result[0, 0] = focal / aspect_ratio
    result[1, 1] = -focal  # WebGPU framebuffer coordinates have a top-left origin.
    result[2, 2] = far_plane / (near_plane - far_plane)
    result[2, 3] = (far_plane * near_plane) / (near_plane - far_plane)
    result[3, 2] = -1.0
    return result


def pack_scene_uniforms(
    model: FloatMatrix,
    view: FloatMatrix,
    projection: FloatMatrix,
    camera_position: Iterable[float],
) -> bytes:
    """Pack three column-major matrices and a padded camera vec4 for WGSL."""
    camera = np.asarray(tuple(camera_position), dtype=np.float32)
    if camera.shape != (3,):
        raise ValueError("Camera position must contain exactly three values.")
    payload = np.concatenate(
        (
            model.T.reshape(-1),
            view.T.reshape(-1),
            projection.T.reshape(-1),
            np.array((camera[0], camera[1], camera[2], 1.0), dtype=np.float32),
        )
    )
    return payload.astype(np.float32, copy=False).tobytes()
