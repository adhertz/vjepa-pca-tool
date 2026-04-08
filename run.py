#!/usr/bin/env python3
"""V-JEPA 2.1 PCA Feature Visualization Tool.

Extracts patch-level features from a video using V-JEPA 2.1 ViT-B
and displays PCA visualizations mapping the top 3 principal components to RGB.

Usage:
    uv run python run.py path/to/video.mp4
    uv run python run.py path/to/video.mp4 --num-frames 8 --output pca.png
"""

import argparse
import os
import sys

import av
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms.functional as TF

CHECKPOINT_URL = "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt"
IMG_SIZE = 384
PATCH_SIZE = 16
TUBELET_SIZE = 2
PATCHES_PER_SIDE = IMG_SIZE // PATCH_SIZE  # 24
EMBED_DIM = 768

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="V-JEPA 2.1 PCA Feature Visualization")
    parser.add_argument("video_path", help="Path to input video file")
    parser.add_argument("--num-frames", type=int, default=16, help="Number of frames to sample (default: 16)")
    parser.add_argument("--device", type=str, default=None, help="Device to use (default: auto-detect mps/cpu)")
    parser.add_argument("--output", type=str, default="pca_visualization.png", help="Output image path")
    parser.add_argument("--no-show", action="store_true", help="Don't display the plot, just save it")
    parser.add_argument("--video-output", type=str, default=None, help="Output side-by-side video path (e.g. output.mp4)")
    parser.add_argument("--fps", type=int, default=8, help="FPS for video output (default: 8)")
    return parser.parse_args(argv)


def get_device(requested=None):
    if requested:
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_video_frames(path, num_frames=16):
    """Load evenly-spaced frames from a video file using PyAV.

    Returns:
        frames: tensor of shape (T, 3, H, W) with values in [0, 1]
        T is guaranteed to be even (for tubelet_size=2).
    """
    container = av.open(path)
    stream = container.streams.video[0]

    # Decode all frames (fine for short videos)
    all_frames = []
    for frame in container.decode(video=0):
        rgb = frame.to_ndarray(format="rgb24")  # (H, W, 3) uint8
        all_frames.append(rgb)
    container.close()

    if len(all_frames) == 0:
        raise ValueError(f"No frames decoded from {path}")

    total = len(all_frames)
    if num_frames > total:
        print(f"Warning: video has only {total} frames, using all of them")
        num_frames = total

    # Ensure even frame count
    if num_frames % 2 != 0:
        num_frames += 1
        if num_frames > total:
            num_frames = total if total % 2 == 0 else total - 1
        if num_frames < 2:
            raise ValueError("Video must have at least 2 frames")

    # Sample evenly-spaced indices
    indices = np.linspace(0, total - 1, num_frames, dtype=int)
    sampled = [all_frames[i] for i in indices]

    # Convert to tensor: (T, 3, H, W) float in [0, 1]
    frames = torch.stack([torch.from_numpy(f).permute(2, 0, 1).float() / 255.0 for f in sampled])
    return frames


def preprocess(frames):
    """Resize and normalize frames for V-JEPA 2.1.

    Args:
        frames: (T, 3, H, W) tensor in [0, 1]

    Returns:
        (1, 3, T, H, W) tensor, normalized with ImageNet stats, resized to 384x384.
    """
    processed = []
    for i in range(frames.shape[0]):
        f = TF.resize(frames[i], [IMG_SIZE, IMG_SIZE], antialias=True)
        f = TF.normalize(f, mean=IMAGENET_MEAN, std=IMAGENET_STD)
        processed.append(f)
    # Stack to (T, 3, 384, 384) then rearrange to (1, 3, T, 384, 384)
    video = torch.stack(processed)  # (T, 3, 384, 384)
    video = video.permute(1, 0, 2, 3).unsqueeze(0)  # (1, 3, T, 384, 384)
    return video


def load_model(device):
    """Load V-JEPA 2.1 ViT-B encoder.

    Works around the upstream bug where VJEPA_BASE_URL points to localhost
    by loading architecture with pretrained=False, then downloading weights separately.
    """
    # Patch the broken URL before loading
    import importlib

    # First, ensure the repo is cached
    torch.hub.list("facebookresearch/vjepa2", trust_repo=True)

    # Patch the URL in the cached module
    hub_dir = torch.hub.get_dir()
    repo_path = os.path.join(hub_dir, "facebookresearch_vjepa2_main")
    if repo_path not in sys.path:
        sys.path.insert(0, repo_path)

    from src.hub.backbones import _clean_backbone_key

    # Load model architecture without pretrained weights
    encoder, _predictor = torch.hub.load(
        "facebookresearch/vjepa2",
        "vjepa2_1_vit_base_384",
        pretrained=False,
        trust_repo=True,
    )

    # Download checkpoint from the correct URL
    print(f"Downloading checkpoint from {CHECKPOINT_URL}...")
    state_dict = torch.hub.load_state_dict_from_url(CHECKPOINT_URL, map_location="cpu")

    # Load encoder weights
    encoder_sd = _clean_backbone_key(state_dict["ema_encoder"])
    encoder.load_state_dict(encoder_sd, strict=True)

    encoder = encoder.to(device).eval()
    return encoder


@torch.no_grad()
def extract_features(encoder, video_tensor, device):
    """Run encoder forward pass and return patch features.

    Args:
        encoder: V-JEPA 2.1 encoder model
        video_tensor: (1, 3, T, 384, 384) preprocessed video tensor
        device: torch device

    Returns:
        features: (1, N, 768) tensor where N = (T/2) * 24 * 24
    """
    x = video_tensor.to(device)
    try:
        features = encoder(x)
    except RuntimeError as e:
        if "mps" in str(device):
            print(f"MPS error ({e}), falling back to CPU...")
            encoder = encoder.to("cpu")
            x = x.to("cpu")
            features = encoder(x)
        else:
            raise
    return features.cpu()


def compute_pca_features(features, num_temporal, h_patches=PATCHES_PER_SIDE, w_patches=PATCHES_PER_SIDE):
    """Compute PCA on patch features and map to RGB.

    Args:
        features: (1, N, 768) tensor
        num_temporal: number of temporal positions (T / tubelet_size)
        h_patches: spatial height in patches
        w_patches: spatial width in patches

    Returns:
        pca_maps: numpy array of shape (num_temporal, h_patches, w_patches, 3) in [0, 1]
    """
    tokens = features.squeeze(0).float().cpu()  # (N, 768)

    # Center
    tokens = tokens - tokens.mean(dim=0, keepdim=True)

    # PCA via low-rank approximation
    U, S, V = torch.pca_lowrank(tokens, q=3)
    projected = tokens @ V[:, :3]  # (N, 3)

    # Normalize each component to [0, 1]
    for i in range(3):
        col = projected[:, i]
        lo, hi = col.min(), col.max()
        projected[:, i] = (col - lo) / (hi - lo + 1e-8)

    # Reshape to spatial maps
    pca_maps = projected.reshape(num_temporal, h_patches, w_patches, 3).numpy()
    return pca_maps


def visualize(original_frames, pca_maps, num_temporal, output_path, show=True):
    """Display original frames and their PCA feature maps.

    Args:
        original_frames: (T, 3, H, W) tensor in [0, 1]
        pca_maps: (num_temporal, 24, 24, 3) numpy array in [0, 1]
        num_temporal: T // tubelet_size
        output_path: path to save the figure
        show: whether to call plt.show()
    """
    if not show:
        matplotlib.use("Agg")

    # Pick a subset if there are too many temporal positions
    max_cols = 8
    if num_temporal > max_cols:
        step = num_temporal // max_cols
        temporal_indices = list(range(0, num_temporal, step))[:max_cols]
    else:
        temporal_indices = list(range(num_temporal))

    n = len(temporal_indices)
    fig, axes = plt.subplots(2, n, figsize=(3 * n, 6))
    if n == 1:
        axes = axes.reshape(2, 1)

    for col, t_idx in enumerate(temporal_indices):
        # Original frame (first of each temporal pair)
        frame_idx = t_idx * TUBELET_SIZE
        if frame_idx >= original_frames.shape[0]:
            frame_idx = original_frames.shape[0] - 1
        frame = original_frames[frame_idx].permute(1, 2, 0).numpy()
        frame = np.clip(frame, 0, 1)

        axes[0, col].imshow(frame)
        axes[0, col].set_title(f"Frame {frame_idx}", fontsize=9)
        axes[0, col].axis("off")

        # PCA map
        pca_img = pca_maps[t_idx]
        axes[1, col].imshow(pca_img, interpolation="bilinear")
        axes[1, col].set_title("PCA features", fontsize=9)
        axes[1, col].axis("off")

    fig.suptitle("V-JEPA 2.1 ViT-B — PCA Feature Visualization", fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved to {output_path}")
    if show:
        plt.show()
    plt.close(fig)


def render_video(original_frames, pca_maps, num_temporal, output_path, fps=8):
    """Render a side-by-side video: original frames on the left, PCA maps on the right.

    Each temporal PCA position corresponds to TUBELET_SIZE original frames.
    The PCA map is held constant for both frames in each pair.

    Args:
        original_frames: (T, 3, H, W) tensor in [0, 1], resized to IMG_SIZE
        pca_maps: (num_temporal, h_patches, w_patches, 3) numpy array in [0, 1]
        num_temporal: T // TUBELET_SIZE
        output_path: path to save the video
        fps: frames per second for the output video
    """
    from PIL import Image

    h, w = IMG_SIZE, IMG_SIZE
    # Ensure even dimensions for yuv420p (already even at 384, but be safe)
    canvas_h = h if h % 2 == 0 else h + 1
    canvas_w = (w * 2) if (w * 2) % 2 == 0 else (w * 2) + 1

    container = av.open(output_path, mode="w")
    stream = container.add_stream("libx264", rate=fps)
    stream.width = canvas_w
    stream.height = canvas_h
    stream.pix_fmt = "yuv420p"
    # High quality encoding
    stream.options = {"crf": "18", "preset": "medium"}

    num_original = original_frames.shape[0]

    for i in range(num_original):
        # Original frame -> uint8 RGB
        frame_np = (original_frames[i].permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)

        # Corresponding PCA map (each PCA position covers TUBELET_SIZE frames)
        t_idx = min(i // TUBELET_SIZE, num_temporal - 1)
        pca_small = pca_maps[t_idx]  # (24, 24, 3) float in [0,1]
        # Upscale PCA map to match frame size using PIL for clean bilinear
        pca_uint8 = (pca_small * 255).clip(0, 255).astype(np.uint8)
        pca_img = Image.fromarray(pca_uint8).resize((w, h), Image.Resampling.BILINEAR)
        pca_np = np.array(pca_img)

        # Compose side by side
        canvas = np.concatenate([frame_np, pca_np], axis=1)
        video_frame = av.VideoFrame.from_ndarray(canvas, format="rgb24")
        for packet in stream.encode(video_frame):
            container.mux(packet)

    # Flush
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    print(f"Saved video to {output_path}")


def main(argv=None):
    args = parse_args(argv)

    if not os.path.isfile(args.video_path):
        sys.exit(f"Error: Video file not found: {args.video_path}")

    device = get_device(args.device)
    print(f"Using device: {device}")

    # Load video
    print("Loading video...")
    num_frames = args.num_frames
    if num_frames % 2 != 0:
        num_frames += 1
    frames = load_video_frames(args.video_path, num_frames)
    actual_t = frames.shape[0]
    print(f"Loaded {actual_t} frames")

    # Keep originals for display (before normalization)
    original_frames = TF.resize(frames, [IMG_SIZE, IMG_SIZE], antialias=True)

    # Preprocess
    print("Preprocessing...")
    video_tensor = preprocess(frames)

    # Load model
    print("Loading V-JEPA 2.1 ViT-B encoder...")
    encoder = load_model(device)

    # Extract features
    print("Extracting features...")
    features = extract_features(encoder, video_tensor, device)
    num_temporal = actual_t // TUBELET_SIZE
    print(f"Features shape: {features.shape} ({num_temporal} temporal positions x {PATCHES_PER_SIDE}x{PATCHES_PER_SIDE} patches)")

    # PCA
    print("Computing PCA...")
    pca_maps = compute_pca_features(features, num_temporal)

    # Visualize (static image)
    print("Generating visualization...")
    visualize(original_frames, pca_maps, num_temporal, args.output, show=not args.no_show)

    # Video output (side-by-side)
    if args.video_output:
        print("Rendering side-by-side video...")
        render_video(original_frames, pca_maps, num_temporal, args.video_output, fps=args.fps)


if __name__ == "__main__":
    main()
