"""Shared test fixtures for V-JEPA 2.1 PCA tool tests."""

import os

import av
import numpy as np
import pytest
import torch
import torch.nn as nn


def make_synthetic_video(path, num_frames=48, width=320, height=240, fps=24):
    """Generate a synthetic test video with distinct spatial regions.

    Creates a video with:
    - A horizontal color gradient background (red->blue)
    - A green circle that moves diagonally across the frame
    This gives PCA meaningful spatial/temporal structure to separate.
    """
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)

    container = av.open(path, mode="w")
    stream = container.add_stream("mpeg4", rate=fps)
    stream.width = width
    stream.height = height
    stream.pix_fmt = "yuv420p"

    for i in range(num_frames):
        # Gradient background: red on left, blue on right
        frame_rgb = np.zeros((height, width, 3), dtype=np.uint8)
        x_grad = np.linspace(0, 255, width, dtype=np.uint8)
        frame_rgb[:, :, 0] = 255 - x_grad[None, :]  # Red channel
        frame_rgb[:, :, 2] = x_grad[None, :]  # Blue channel
        # Add slight vertical gradient for more variety
        y_grad = np.linspace(50, 200, height, dtype=np.uint8)
        frame_rgb[:, :, 1] = y_grad[:, None]  # Green background

        # Moving green circle
        t = i / num_frames
        cx = int(width * (0.2 + 0.6 * t))
        cy = int(height * (0.2 + 0.6 * t))
        radius = 30
        yy, xx = np.ogrid[:height, :width]
        mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= radius**2
        frame_rgb[mask, 0] = 0
        frame_rgb[mask, 1] = 255
        frame_rgb[mask, 2] = 0

        frame = av.VideoFrame.from_ndarray(frame_rgb, format="rgb24")
        for packet in stream.encode(frame):
            container.mux(packet)

    # Flush
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    return path


@pytest.fixture
def synthetic_video(tmp_path):
    """Create a synthetic test video and return its path."""
    path = str(tmp_path / "test_video.mp4")
    make_synthetic_video(path)
    return path


@pytest.fixture
def examples_video():
    """Create (or reuse) the examples/test_video.mp4 and return its path."""
    path = os.path.join(os.path.dirname(__file__), "examples", "test_video.mp4")
    if not os.path.isfile(path):
        make_synthetic_video(path)
    return path


class MockEncoder(nn.Module):
    """A fake encoder that returns random features with the correct shape."""

    def __init__(self, embed_dim=768):
        super().__init__()
        self.embed_dim = embed_dim
        # Need at least one parameter so .to(device) works
        self._dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B = x.shape[0]
        if x.ndim == 5:
            T = x.shape[2] // 2  # tubelet_size=2
            H = x.shape[3] // 16  # patch_size=16
            W = x.shape[4] // 16
        else:
            T = 1
            H = x.shape[2] // 16
            W = x.shape[3] // 16
        N = T * H * W
        # Return spatially structured features so PCA has something to find
        # Create features that vary by spatial position
        features = torch.randn(B, N, self.embed_dim, device=x.device)
        # Add spatial bias: tokens from the same spatial region are more similar
        spatial_bias = torch.randn(1, H * W, self.embed_dim, device=x.device).repeat(1, T, 1)
        features = features + spatial_bias * 2.0
        return features


@pytest.fixture
def mock_encoder():
    """Return a MockEncoder instance."""
    return MockEncoder()
