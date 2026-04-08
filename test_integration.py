"""Integration tests for V-JEPA 2.1 PCA tool.

These tests download the real model checkpoint (cached after first run).
Mark with @pytest.mark.slow to skip in fast CI.
"""

import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pytest
import torch

from conftest import make_synthetic_video
from run import (
    compute_pca_features,
    extract_features,
    get_device,
    load_model,
    load_video_frames,
    preprocess,
    visualize,
    IMG_SIZE,
    PATCHES_PER_SIDE,
    TUBELET_SIZE,
)

slow = pytest.mark.slow


@slow
class TestFullPipeline:
    """End-to-end test with the real V-JEPA 2.1 ViT-B model."""

    @pytest.fixture(autouse=True)
    def setup(self, examples_video):
        self.video_path = examples_video

    def test_full_pipeline(self, tmp_path):
        device = get_device("cpu")  # Use CPU for test stability

        # Load video
        num_frames = 8
        frames = load_video_frames(self.video_path, num_frames)
        assert frames.shape[0] == num_frames

        # Preprocess
        import torchvision.transforms.functional as TF
        original_frames = TF.resize(frames, [IMG_SIZE, IMG_SIZE], antialias=True)
        video_tensor = preprocess(frames)
        assert video_tensor.shape == (1, 3, num_frames, IMG_SIZE, IMG_SIZE)

        # Load model
        encoder = load_model(device)

        # Extract features
        features = extract_features(encoder, video_tensor, device)
        num_temporal = num_frames // TUBELET_SIZE
        expected_tokens = num_temporal * PATCHES_PER_SIDE * PATCHES_PER_SIDE
        assert features.shape == (1, expected_tokens, 768)

        # PCA
        pca_maps = compute_pca_features(features, num_temporal)
        assert pca_maps.shape == (num_temporal, PATCHES_PER_SIDE, PATCHES_PER_SIDE, 3)
        assert pca_maps.min() >= 0.0
        assert pca_maps.max() <= 1.0 + 1e-6
        # PCA should have meaningful spatial structure
        assert pca_maps.std() > 0.01

        # Visualize
        output_path = str(tmp_path / "integration_test_output.png")
        visualize(original_frames, pca_maps, num_temporal, output_path, show=False)
        assert os.path.isfile(output_path)
        assert os.path.getsize(output_path) > 1000  # Should be a real image

    def test_cli_entrypoint(self, tmp_path):
        output_path = str(tmp_path / "cli_test_output.png")
        result = subprocess.run(
            [
                sys.executable,
                "run.py",
                self.video_path,
                "--num-frames", "8",
                "--output", output_path,
                "--no-show",
                "--device", "cpu",
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert result.returncode == 0, f"stdout: {result.stdout}\nstderr: {result.stderr}"
        assert os.path.isfile(output_path)
        assert os.path.getsize(output_path) > 1000

    def test_cli_video_output(self, tmp_path):
        png_path = str(tmp_path / "cli_test.png")
        video_path = str(tmp_path / "cli_test_output.mp4")
        result = subprocess.run(
            [
                sys.executable,
                "run.py",
                self.video_path,
                "--num-frames", "8",
                "--output", png_path,
                "--video-output", video_path,
                "--no-show",
                "--device", "cpu",
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert result.returncode == 0, f"stdout: {result.stdout}\nstderr: {result.stderr}"
        assert os.path.isfile(video_path)
        assert os.path.getsize(video_path) > 1000

    def test_cli_export(self, tmp_path):
        export_dir = str(tmp_path / "export_data")
        png_path = str(tmp_path / "cli_test.png")
        result = subprocess.run(
            [
                sys.executable,
                "run.py",
                self.video_path,
                "--num-frames", "8",
                "--output", png_path,
                "--export", export_dir,
                "--num-components", "16",
                "--no-show",
                "--device", "cpu",
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert result.returncode == 0, f"stdout: {result.stdout}\nstderr: {result.stderr}"
        assert os.path.isfile(os.path.join(export_dir, "meta.json"))
        assert os.path.isfile(os.path.join(export_dir, "pca_features.bin"))
        assert os.path.isfile(os.path.join(export_dir, "pca_transform.json"))
        assert os.path.isdir(os.path.join(export_dir, "frames"))
        # Check frame count
        jpgs = [f for f in os.listdir(os.path.join(export_dir, "frames")) if f.endswith(".jpg")]
        assert len(jpgs) == 8
