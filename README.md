# Deferred Cube Lab

A small, standalone rendering experiment for testing a **deferred PBR** pipeline before deciding what belongs in Faust.

It renders one cube centered at the world origin. The cube rotates independently around X, Y, and Z; the camera stays fixed. All material texture slots are intentionally left for you to fill in.

## What this experiment tests

1. **Geometry pass:** the cube writes albedo/roughness, world-space normal/metallic, and world position/AO into three G-buffer attachments.
2. **Lighting pass:** a fullscreen triangle reads those attachments and applies Cook–Torrance PBR lighting.
3. **Presentation:** the lit result is tone-mapped and sent to the window.

This is **deferred PBR**, not a choice between two mutually exclusive things: PBR is the shading model, while deferred rendering is the render-pass architecture. A useful later comparison is deferred PBR versus forward PBR using the same material and lighting.

## Requirements

- Python 3.11+
- A Vulkan-capable GPU driver and Vulkan loader
- Linux desktop session with a working window system (Wayland users may need XWayland)
- Python packages installed from pyproject.toml

On Arch Linux, install the Vulkan loader and tools:

\`\`\`bash
sudo pacman -S vulkan-icd-loader vulkan-tools
\`\`\`

The project uses wgpu-py/wgpu-native as its Python-facing GPU API and selects the Vulkan backend by default. You can override that by setting WGPU_BACKEND_TYPE before launch.

## Install and run

\`\`\`bash
git clone https://github.com/bann6r/deferred.git
cd deferred

python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"

python -m deferred_lab
\`\`\`

Run the tests:

\`\`\`bash
pytest
\`\`\`

## Add your textures

Open src/deferred_lab/app.py and fill in the five assignments near the top. Each value should be a path to an image file; leave it as None to use that channel's neutral fallback value.

\`\`\`python
# insert textures here
ALBEDO = None

# insert textures here
NORMAL = None

# insert textures here
ROUGHNESS = None

# insert textures here
METALLIC = None

# insert textures here
AO = None
\`\`\`

The image loader converts supplied files to RGBA. Albedo is interpreted as sRGB; normal, roughness, metallic, and AO are interpreted as linear data. Normal maps are applied using a derivative-based tangent frame, so the cube's face UVs are already present.

## Controls and scene

There are no movement controls: the camera is fixed. The cube's position is always (0, 0, 0). Its three angular velocities are randomized once at startup, then integrated using frame time so rotation speed is independent of FPS.

## Current scope

- One cube, one fixed camera
- Three G-buffer color targets plus depth
- One directional light and one point light
- Cook–Torrance BRDF with GGX distribution, Smith geometry, and Schlick Fresnel
- Optional albedo, normal, roughness, metallic, and AO textures
- No shadows, image-based lighting, transparency, or MSAA yet

This repository is an isolated experiment. It does not import, modify, or depend on Faust or Anura.
