# Assets

Lightweight power-of-two textures generated for the realistic dry Indian road scene and referenced via relative URLs from `worlds/roadguard.wbt`:

| File | Resolution | Format | Purpose |
| --- | --- | --- | --- |
| `indian_road_asphalt.jpg` | `1024×1024` | RGB JPEG | Seamless weathered Indian urban asphalt tile (`TextureTransform scale 36 2` over `140×7.6 m`) |
| `indian_road_roughness.jpg` | `512×512` | Grayscale JPEG | Subtle roughness variation matching the asphalt grain (`roughnessMap`) |
| `pothole_india_1.jpg` | `512×512` | RGB JPEG | Top-down medium jagged Indian pothole blended onto the local asphalt UV at `POTHOLE_1` `(28.0, +0.08) m` (cavity `~0.88 × 0.65 m` on `1.38 × 1.08 m` patch) |
| `pothole_india_2.jpg` | `512×512` | RGB JPEG | Top-down large Indian pothole with reddish-brown sub-base gravel blended onto the local asphalt UV at `POTHOLE_2` `(58.0, -0.10) m` (cavity `~1.06 × 0.76 m` on `1.52 × 1.24 m` patch) |

All textures are opaque (no alpha channel) so Webots applies full trilinear and anisotropic mipmap filtering and receives shadows cleanly on both integrated graphics and `webots.cloud`.
