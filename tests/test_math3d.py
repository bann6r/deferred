from __future__ import annotations

import numpy as np
import pytest

from deferred_lab.math3d import (
    look_at,
    pack_scene_uniforms,
    perspective,
    rotation_matrix_xyz,
)


def test_rotation_keeps_cube_origin_fixed() -> None:
    model = rotation_matrix_xyz(0.7, -1.2, 2.1)
    origin = model @ np.array((0.0, 0.0, 0.0, 1.0), dtype=np.float32)
    assert np.allclose(origin, (0.0, 0.0, 0.0, 1.0))


def test_rotation_is_orthonormal() -> None:
    model = rotation_matrix_xyz(0.2, 0.8, -0.4)
    rotation = model[:3, :3]
    assert np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)


def test_perspective_maps_near_and_far_to_webgpu_depth_range() -> None:
    near, far = 0.1, 100.0
    projection = perspective(np.deg2rad(55.0), 16 / 9, near, far)

    near_clip = projection @ np.array((0.0, 0.0, -near, 1.0), dtype=np.float32)
    far_clip = projection @ np.array((0.0, 0.0, -far, 1.0), dtype=np.float32)

    assert near_clip[2] / near_clip[3] == pytest.approx(0.0, abs=1e-6)
    assert far_clip[2] / far_clip[3] == pytest.approx(1.0, abs=1e-6)


def test_look_at_places_target_on_negative_view_z() -> None:
    view = look_at((0.0, 0.0, 5.0), (0.0, 0.0, 0.0))
    target_in_view = view @ np.array((0.0, 0.0, 0.0, 1.0), dtype=np.float32)
    assert np.allclose(target_in_view, (0.0, 0.0, -5.0, 1.0))


def test_scene_uniform_buffer_has_expected_size() -> None:
    identity = np.eye(4, dtype=np.float32)
    packed = pack_scene_uniforms(identity, identity, identity, (1.0, 2.0, 3.0))
    assert len(packed) == 208
