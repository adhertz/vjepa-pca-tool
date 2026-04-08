# V-JEPA 2.1 PCA Feature Visualization

A CLI tool that extracts patch-level features from video using Meta's [V-JEPA 2.1](https://github.com/facebookresearch/vjepa2) vision model and visualizes them as PCA color maps.

The top 3 principal components of the 768-dimensional patch features are mapped to RGB, producing a spatial map where similarly-colored regions share similar learned representations.

![PCA visualization example](examples/pca_output_64f.png)

## How it works

1. Loads evenly-spaced frames from a video file
2. Runs them through the V-JEPA 2.1 ViT-B encoder (80M params, 384x384 resolution)
3. Extracts patch-level features (24x24 spatial grid per temporal position, 768-dim each)
4. Computes PCA across all patch tokens, maps the first 3 components to RGB
5. Outputs a static PNG grid and/or a side-by-side MP4 video

## Requirements

- macOS (Apple Silicon) or Linux
- Python 3.12+
- [uv](https://docs.astral.sh/uv/) for dependency management

## Setup

```bash
git clone https://github.com/adhertz/vjepa-pca-tool.git
cd vjepa-pca-tool
uv sync
```

All dependencies are installed into a local `.venv/` — no global installs needed.

## Usage

```bash
# Basic usage — outputs pca_visualization.png and opens a plot window
uv run python run.py path/to/video.mp4

# With options
uv run python run.py path/to/video.mp4 \
  --num-frames 64 \
  --output pca.png \
  --video-output side_by_side.mp4 \
  --fps 8 \
  --device mps \
  --no-show
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--num-frames` | 64 | Number of frames to sample from the video |
| `--device` | auto | `mps`, `cpu`, or auto-detect |
| `--output` | `pca_visualization.png` | Path for the static PNG grid |
| `--video-output` | none | Path for side-by-side MP4 (original + PCA) |
| `--fps` | 8 | FPS for video output |
| `--no-show` | off | Skip opening the plot window |

## Model details

- **Model**: V-JEPA 2.1 ViT-B/16 (80M parameters, distilled from ViT-G)
- **Resolution**: 384x384, patch size 16x16 (24x24 spatial grid)
- **Temporal**: tubelet_size=2, so every 2 input frames produce 1 temporal position
- **Checkpoint**: downloaded automatically from `dl.fbaipublicfiles.com` (~300MB, cached by torch.hub)
- **Architecture source**: [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2) via torch.hub

The default of 64 frames matches the model's training config (`fpc64`). Videos shorter than 64 frames use all available frames. Frame count must be even (enforced automatically).

### Upstream workaround

The official vjepa2 repo has a [known bug](https://github.com/facebookresearch/vjepa2/issues/138) where the checkpoint download URL points to `localhost`. This tool works around it by loading the model architecture with `pretrained=False` and downloading weights separately from the correct URL.

## Testing

The test suite uses a **programmatically generated synthetic video** (colored circle moving over a gradient background) — no external test data needed.

```bash
# Unit tests — fast, no model download, no network
uv run pytest test_unit.py -v

# Integration tests — downloads the real checkpoint (~300MB, cached after first run)
uv run pytest test_integration.py -v

# All tests
uv run pytest -v
```

### Test breakdown

- **17 unit tests**: video loading, preprocessing, PCA computation, visualization output, video rendering
- **3 integration tests**: full pipeline with real model, CLI entrypoint, video output CLI

## Project structure

```
run.py              # Main CLI tool
conftest.py         # Test fixtures (synthetic video generator, mock encoder)
test_unit.py        # Unit tests (no network)
test_integration.py # Integration tests (real model)
pyproject.toml      # Dependencies (managed by uv)
examples/           # Generated test assets (gitignored)
```

## References

- [V-JEPA 2.1 paper](https://arxiv.org/abs/2603.14482) — Unlocking Dense Features in Video Self-Supervised Learning
- [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2) — Official PyTorch code and models
- [V-JEPA 2 HuggingFace collection](https://huggingface.co/collections/facebook/v-jepa-2) — Pre-trained checkpoints
