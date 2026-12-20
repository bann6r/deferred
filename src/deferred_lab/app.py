"""Window, GPU resources, and two-pass deferred cube renderer."""

from __future__ import annotations

import os
import sys

# Keep this before importing wgpu: Linux defaults to Vulkan for this experiment.
if sys.platform.startswith("linux"):
    os.environ.setdefault("WGPU_BACKEND_TYPE", "Vulkan")

import random
import time
from pathlib import Path

import numpy as np
from PIL import Image
import wgpu
from rendercanvas.auto import RenderCanvas, loop

from .math3d import look_at, pack_scene_uniforms, perspective, rotation_matrix_xyz


WINDOW_SIZE = (1280, 720)
GBUFFER_SIZE = (1280, 720)
UNIFORM_SIZE = 208  # 3 x mat4 + 1 x vec4, all 16-byte aligned.
CAMERA_POSITION = (3.8, 3.0, 5.2)

# Material maps live in the repository-level textures/ directory.
TEXTURE_DIR = Path(__file__).resolve().parents[2] / "textures"
ARM_MAP = TEXTURE_DIR / "rock_wall_11_arm_8k.jpg"

ALBEDO = TEXTURE_DIR / "rock_wall_11_diff_8k.jpg"
NORMAL = TEXTURE_DIR / "rock_wall_11_nor_gl_8k.jpg"
# The ARM map packs AO in R, roughness in G, and metallic in B.
ROUGHNESS = (ARM_MAP, "g")
METALLIC = (ARM_MAP, "b")
AO = (ARM_MAP, "r")

# The source images are 8K; keep GPU memory use reasonable on mid-range GPUs.
MAX_TEXTURE_DIMENSION = 2048


class DeferredCubeDemo:
    """One origin-centered cube rendered through a G-buffer and lighting pass."""

    def __init__(self) -> None:
        self.canvas = RenderCanvas(
            title="Deferred Cube Lab",
            size=WINDOW_SIZE,
            update_mode="continuous",
        )
        self.context = self.canvas.get_wgpu_context()
        self.adapter = wgpu.gpu.request_adapter_sync(
            canvas=self.context,
            power_preference="high-performance",
        )
        if self.adapter is None:
            raise RuntimeError("No compatible GPU adapter was found.")

        self.device = self.adapter.request_device_sync()
        self.surface_format = self.context.get_preferred_format(self.adapter)
        self.context.configure(
            device=self.device,
            format=self.surface_format,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
        )

        self.camera_view = look_at(CAMERA_POSITION, (0.0, 0.0, 0.0))
        self.camera_projection = perspective(
            np.deg2rad(55.0),
            GBUFFER_SIZE[0] / GBUFFER_SIZE[1],
            0.1,
            100.0,
        )
        self.rotation_speeds = tuple(
            random.choice((-1.0, 1.0)) * random.uniform(0.25, 0.85)
            for _ in range(3)
        )
        self.started_at = time.perf_counter()

        self.scene_uniform = self.device.create_buffer(
            label="scene uniforms",
            size=UNIFORM_SIZE,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
        )
        self.vertex_buffer, self.index_buffer, self.index_count = self._create_cube_mesh()
        self.geometry_pipeline = self._create_geometry_pipeline()
        self.lighting_pipeline = self._create_lighting_pipeline()
        self.geometry_scene_group = self._create_scene_group(
            self.geometry_pipeline.get_bind_group_layout(0)
        )
        self.lighting_scene_group = self._create_scene_group(
            self.lighting_pipeline.get_bind_group_layout(0)
        )

        self.material_textures: list[wgpu.GPUTexture] = []
        self.material_group = self._create_material_group()
        self.gbuffer_textures: list[wgpu.GPUTexture] = []
        self.gbuffer_group = None
        self._create_gbuffer()

        info = self.adapter.info
        print(
            "[Deferred] GPU:",
            info.get("device", info.get("description", "unknown adapter")),
        )
        print("[Deferred] Backend requested: Vulkan")
        print(
            "[Deferred] Random XYZ angular speeds:",
            ", ".join(f"{speed:+.2f} rad/s" for speed in self.rotation_speeds),
        )

    def _shader(self, filename: str) -> wgpu.GPUShaderModule:
        source = (Path(__file__).parent / "shaders" / filename).read_text(
            encoding="utf-8"
        )
        return self.device.create_shader_module(label=filename, code=source)

    def _create_cube_mesh(self):
        """Create a cube with face-local normals and UVs (24 vertices, 36 indices)."""
        faces = (
            (
                ((-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)),
                (0, 0, 1),
            ),
            (
                ((1, -1, -1), (-1, -1, -1), (-1, 1, -1), (1, 1, -1)),
                (0, 0, -1),
            ),
            (
                ((1, -1, 1), (1, -1, -1), (1, 1, -1), (1, 1, 1)),
                (1, 0, 0),
            ),
            (
                ((-1, -1, -1), (-1, -1, 1), (-1, 1, 1), (-1, 1, -1)),
                (-1, 0, 0),
            ),
            (
                ((-1, 1, 1), (1, 1, 1), (1, 1, -1), (-1, 1, -1)),
                (0, 1, 0),
            ),
            (
                ((-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)),
                (0, -1, 0),
            ),
        )
        face_uvs = ((0, 0), (1, 0), (1, 1), (0, 1))
        vertices: list[tuple[float, ...]] = []
        indices: list[int] = []
        for positions, normal in faces:
            first = len(vertices)
            for position, uv in zip(positions, face_uvs, strict=True):
                vertices.append((*position, *normal, *uv))
            indices.extend((first, first + 1, first + 2, first, first + 2, first + 3))

        vertex_data = np.asarray(vertices, dtype=np.float32)
        index_data = np.asarray(indices, dtype=np.uint16)
        vertex_buffer = self.device.create_buffer_with_data(
            label="cube vertices",
            data=vertex_data.tobytes(),
            usage=wgpu.BufferUsage.VERTEX,
        )
        index_buffer = self.device.create_buffer_with_data(
            label="cube indices",
            data=index_data.tobytes(),
            usage=wgpu.BufferUsage.INDEX,
        )
        return vertex_buffer, index_buffer, int(index_data.size)

    def _create_geometry_pipeline(self) -> wgpu.GPURenderPipeline:
        shader = self._shader("geometry.wgsl")
        return self.device.create_render_pipeline(
            label="G-buffer geometry pipeline",
            layout=wgpu.AutoLayoutMode.auto,
            vertex={
                "module": shader,
                "entry_point": "vs_main",
                "buffers": [
                    {
                        "array_stride": 32,
                        "step_mode": "vertex",
                        "attributes": [
                            {"format": "float32x3", "offset": 0, "shader_location": 0},
                            {"format": "float32x3", "offset": 12, "shader_location": 1},
                            {"format": "float32x2", "offset": 24, "shader_location": 2},
                        ],
                    }
                ],
            },
            primitive={
                "topology": "triangle-list",
                "front_face": "ccw",
                "cull_mode": "back",
            },
            depth_stencil={
                "format": "depth24plus",
                "depth_write_enabled": True,
                "depth_compare": "less",
            },
            fragment={
                "module": shader,
                "entry_point": "fs_main",
                "targets": [
                    {"format": "rgba16float"},
                    {"format": "rgba16float"},
                    {"format": "rgba16float"},
                ],
            },
        )

    def _create_lighting_pipeline(self) -> wgpu.GPURenderPipeline:
        shader = self._shader("lighting.wgsl")
        return self.device.create_render_pipeline(
            label="deferred PBR lighting pipeline",
            layout=wgpu.AutoLayoutMode.auto,
            vertex={
                "module": shader,
                "entry_point": "vs_fullscreen",
            },
            primitive={"topology": "triangle-list"},
            fragment={
                "module": shader,
                "entry_point": "fs_main",
                "targets": [{"format": self.surface_format}],
            },
        )

    def _create_scene_group(self, layout) -> wgpu.GPUBindGroup:
        return self.device.create_bind_group(
            label="scene uniform bind group",
            layout=layout,
            entries=[
                {
                    "binding": 0,
                    "resource": {
                        "buffer": self.scene_uniform,
                        "offset": 0,
                        "size": UNIFORM_SIZE,
                    },
                }
            ],
        )

    def _load_texture_pixels(
        self,
        source: str | Path | tuple[str | Path, str] | None,
        fallback: tuple[int, int, int, int],
    ) -> tuple[int, int, bytes]:
        if source is None:
            return 1, 1, bytes(fallback)

        channel = None
        texture_path: str | Path
        if isinstance(source, tuple):
            texture_path, channel = source
        else:
            texture_path = source

        path = Path(texture_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Texture file does not exist: {path}")
        with Image.open(path) as image:
            rgba = image.convert("RGBA")
            rgba.thumbnail(
                (MAX_TEXTURE_DIMENSION, MAX_TEXTURE_DIMENSION),
                Image.Resampling.LANCZOS,
            )
            if channel is not None:
                channel_name = channel.upper()
                if channel_name not in ("R", "G", "B", "A"):
                    raise ValueError(
                        f"Unsupported texture channel {channel!r} for {path}; "
                        "use R, G, B, or A."
                    )
                grayscale = rgba.getchannel(channel_name)
                alpha = Image.new("L", rgba.size, 255)
                rgba = Image.merge(
                    "RGBA", (grayscale, grayscale, grayscale, alpha)
                )

            width, height = rgba.size
            if width <= 0 or height <= 0:
                raise ValueError(f"Texture has invalid dimensions: {path}")
            return width, height, rgba.tobytes()

    def _create_material_texture(
        self,
        name: str,
        source: str | Path | tuple[str | Path, str] | None,
        fallback: tuple[int, int, int, int],
        *,
        srgb: bool = False,
    ) -> wgpu.GPUTexture:
        width, height, pixels = self._load_texture_pixels(source, fallback)
        texture_format = "rgba8unorm-srgb" if srgb else "rgba8unorm"
        texture = self.device.create_texture(
            label=f"material {name}",
            size=(width, height, 1),
            mip_level_count=1,
            sample_count=1,
            dimension="2d",
            format=texture_format,
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
        )

        # WebGPU texture uploads require 256-byte row alignment.
        row_size = width * 4
        aligned_row_size = (row_size + 255) & ~255
        source_rows = np.frombuffer(pixels, dtype=np.uint8).reshape(height, row_size)
        padded_rows = np.zeros((height, aligned_row_size), dtype=np.uint8)
        padded_rows[:, :row_size] = source_rows
        self.device.queue.write_texture(
            {"texture": texture, "mip_level": 0, "origin": (0, 0, 0)},
            padded_rows.tobytes(),
            {
                "offset": 0,
                "bytes_per_row": aligned_row_size,
                "rows_per_image": height,
            },
            (width, height, 1),
        )
        self.material_textures.append(texture)
        return texture

    def _create_material_group(self) -> wgpu.GPUBindGroup:
        materials = (
            ("albedo", ALBEDO, (180, 180, 180, 255), True),
            ("normal", NORMAL, (128, 128, 255, 255), False),
            ("roughness", ROUGHNESS, (150, 150, 150, 255), False),
            ("metallic", METALLIC, (0, 0, 0, 255), False),
            ("ao", AO, (255, 255, 255, 255), False),
        )
        views = []
        for name, source, fallback, srgb in materials:
            texture = self._create_material_texture(
                name, source, fallback, srgb=srgb
            )
            views.append(texture.create_view())

        sampler = self.device.create_sampler(
            label="material texture sampler",
            address_mode_u="repeat",
            address_mode_v="repeat",
            mag_filter="linear",
            min_filter="linear",
            mipmap_filter="nearest",
        )
        entries = [
            {"binding": index, "resource": view}
            for index, view in enumerate(views)
        ]
        entries.append({"binding": 5, "resource": sampler})
        return self.device.create_bind_group(
            label="material texture bind group",
            layout=self.geometry_pipeline.get_bind_group_layout(1),
            entries=entries,
        )

    def _create_gbuffer(self) -> None:
        width, height = GBUFFER_SIZE
        for label in ("albedo roughness", "normal metallic", "world position AO"):
            texture = self.device.create_texture(
                label=f"G-buffer {label}",
                size=(width, height, 1),
                mip_level_count=1,
                sample_count=1,
                dimension="2d",
                format="rgba16float",
                usage=(
                    wgpu.TextureUsage.RENDER_ATTACHMENT
                    | wgpu.TextureUsage.TEXTURE_BINDING
                ),
            )
            self.gbuffer_textures.append(texture)

        self.depth_texture = self.device.create_texture(
            label="G-buffer depth",
            size=(width, height, 1),
            mip_level_count=1,
            sample_count=1,
            dimension="2d",
            format="depth24plus",
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
        )
        views = [texture.create_view() for texture in self.gbuffer_textures]
        self.depth_view = self.depth_texture.create_view()
        sampler = self.device.create_sampler(
            label="G-buffer point sampler",
            address_mode_u="clamp-to-edge",
            address_mode_v="clamp-to-edge",
            mag_filter="nearest",
            min_filter="nearest",
        )
        entries = [
            {"binding": index, "resource": view}
            for index, view in enumerate(views)
        ]
        entries.append({"binding": 3, "resource": sampler})
        self.gbuffer_group = self.device.create_bind_group(
            label="G-buffer lighting inputs",
            layout=self.lighting_pipeline.get_bind_group_layout(1),
            entries=entries,
        )

    def _write_scene_uniforms(self, elapsed: float) -> None:
        angles = tuple(speed * elapsed for speed in self.rotation_speeds)
        model = rotation_matrix_xyz(*angles)
        uniform_data = pack_scene_uniforms(
            model,
            self.camera_view,
            self.camera_projection,
            CAMERA_POSITION,
        )
        self.device.queue.write_buffer(self.scene_uniform, 0, uniform_data)

    def draw_frame(self) -> None:
        elapsed = time.perf_counter() - self.started_at
        self._write_scene_uniforms(elapsed)

        encoder = self.device.create_command_encoder(label="deferred frame")

        geometry_pass = encoder.begin_render_pass(
            label="geometry pass: fill G-buffer",
            color_attachments=[
                {
                    "view": texture.create_view(),
                    "clear_value": (0.0, 0.0, 0.0, 0.0),
                    "load_op": "clear",
                    "store_op": "store",
                }
                for texture in self.gbuffer_textures
            ],
            depth_stencil_attachment={
                "view": self.depth_view,
                "depth_clear_value": 1.0,
                "depth_load_op": "clear",
                "depth_store_op": "store",
            },
        )
        geometry_pass.set_pipeline(self.geometry_pipeline)
        geometry_pass.set_bind_group(0, self.geometry_scene_group)
        geometry_pass.set_bind_group(1, self.material_group)
        geometry_pass.set_vertex_buffer(0, self.vertex_buffer)
        geometry_pass.set_index_buffer(self.index_buffer, "uint16")
        geometry_pass.draw_indexed(self.index_count)
        geometry_pass.end()

        current_texture = self.context.get_current_texture()
        lighting_pass = encoder.begin_render_pass(
            label="lighting pass: shade G-buffer",
            color_attachments=[
                {
                    "view": current_texture.create_view(),
                    "clear_value": (0.018, 0.024, 0.035, 1.0),
                    "load_op": "clear",
                    "store_op": "store",
                }
            ],
        )
        lighting_pass.set_pipeline(self.lighting_pipeline)
        lighting_pass.set_bind_group(0, self.lighting_scene_group)
        lighting_pass.set_bind_group(1, self.gbuffer_group)
        lighting_pass.draw(3)
        lighting_pass.end()

        self.device.queue.submit([encoder.finish()])

    def run(self) -> None:
        """Start the rendercanvas event loop."""
        print("[Deferred] Starting deferred PBR cube experiment.")
        self.canvas.request_draw(self.draw_frame)
        loop.run()


def main() -> int:
    """Convenience entry point for direct invocation."""
    DeferredCubeDemo().run()
    return 0
