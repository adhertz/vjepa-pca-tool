"""Unit tests for V-JEPA 2.1 PCA tool. No network or model download required."""

import os

import av
import matplotlib
matplotlib.use("Agg")

import numpy as np
import pytest
import torch

from run import (
    compute_pca,
    compute_pca_features,
    export_features,
    extract_features,
    get_device,
    load_video_frames,
    preprocess,
    render_video,
    visualize,
    PATCHES_PER_SIDE,
    TUBELET_SIZE,
    IMG_SIZE,
)


class TestLoadVideoFrames:
    def test_shape(self, synthetic_video):
        frames = load_video_frames(synthetic_video, num_frames=8)
        assert frames.ndim == 4
        assert frames.shape[0] == 8
        assert frames.shape[1] == 3  # channels

    def test_values_in_range(self, synthetic_video):
        frames = load_video_frames(synthetic_video, num_frames=8)
        assert frames.min() >= 0.0
        assert frames.max() <= 1.0

    def test_count(self, synthetic_video):
        frames = load_video_frames(synthetic_video, num_frames=4)
        assert frames.shape[0] == 4

    def test_odd_becomes_even(self, synthetic_video):
        frames = load_video_frames(synthetic_video, num_frames=7)
        assert frames.shape[0] % 2 == 0

    def test_clamps_to_available(self, synthetic_video):
        # Video has 48 frames; requesting 200 should clamp
        frames = load_video_frames(synthetic_video, num_frames=200)
        assert frames.shape[0] <= 48
        assert frames.shape[0] % 2 == 0


class TestPreprocess:
    def test_output_shape(self, synthetic_video):
        frames = load_video_frames(synthetic_video, num_frames=8)
        processed = preprocess(frames)
        assert processed.shape == (1, 3, 8, IMG_SIZE, IMG_SIZE)

    def test_normalization_range(self, synthetic_video):
        frames = load_video_frames(synthetic_video, num_frames=4)
        processed = preprocess(frames)
        # After ImageNet normalization, values should roughly be in [-3, 3]
        assert processed.min() > -5.0
        assert processed.max() < 5.0


class TestComputePcaFeatures:
    def test_shape(self, mock_encoder):
        num_frames = 8
        num_temporal = num_frames // TUBELET_SIZE
        n_tokens = num_temporal * PATCHES_PER_SIDE * PATCHES_PER_SIDE
        features = torch.randn(1, n_tokens, 768)
        pca_maps = compute_pca_features(features, num_temporal)
        assert pca_maps.shape == (num_temporal, PATCHES_PER_SIDE, PATCHES_PER_SIDE, 3)

    def test_range(self):
        num_temporal = 4
        n_tokens = num_temporal * PATCHES_PER_SIDE * PATCHES_PER_SIDE
        features = torch.randn(1, n_tokens, 768)
        pca_maps = compute_pca_features(features, num_temporal)
        assert pca_maps.min() >= 0.0
        assert pca_maps.max() <= 1.0 + 1e-6

    def test_not_uniform(self):
        """PCA output should have spatial variance, not be all one color."""
        num_temporal = 4
        n_tokens = num_temporal * PATCHES_PER_SIDE * PATCHES_PER_SIDE
        # Create features with spatial structure
        features = torch.randn(1, n_tokens, 768)
        # Add position-dependent bias
        pos_bias = torch.linspace(0, 5, n_tokens).unsqueeze(1).expand(-1, 768)
        features[0] += pos_bias
        pca_maps = compute_pca_features(features, num_temporal)
        # Should have meaningful variance
        assert pca_maps.std() > 0.05


class TestGetDevice:
    def test_returns_device(self):
        device = get_device()
        assert isinstance(device, torch.device)

    def test_explicit_cpu(self):
        device = get_device("cpu")
        assert device == torch.device("cpu")


class TestExtractFeatures:
    def test_with_mock(self, mock_encoder):
        num_frames = 8
        video = torch.randn(1, 3, num_frames, IMG_SIZE, IMG_SIZE)
        features = extract_features(mock_encoder, video, torch.device("cpu"))
        num_temporal = num_frames // TUBELET_SIZE
        expected_tokens = num_temporal * PATCHES_PER_SIDE * PATCHES_PER_SIDE
        assert features.shape == (1, expected_tokens, 768)


class TestVisualize:
    def test_saves_file(self, synthetic_video, tmp_path):
        frames = load_video_frames(synthetic_video, num_frames=8)
        num_temporal = 8 // TUBELET_SIZE
        # Resize originals to match what main() does
        import torchvision.transforms.functional as TF
        original_frames = TF.resize(frames, [IMG_SIZE, IMG_SIZE], antialias=True)
        pca_maps = np.random.rand(num_temporal, PATCHES_PER_SIDE, PATCHES_PER_SIDE, 3).astype(np.float32)

        output_path = str(tmp_path / "test_output.png")
        visualize(original_frames, pca_maps, num_temporal, output_path, show=False)

        assert os.path.isfile(output_path)
        assert os.path.getsize(output_path) > 0


class TestRenderVideo:
    def test_saves_video(self, synthetic_video, tmp_path):
        frames = load_video_frames(synthetic_video, num_frames=8)
        num_temporal = 8 // TUBELET_SIZE
        import torchvision.transforms.functional as TF
        original_frames = TF.resize(frames, [IMG_SIZE, IMG_SIZE], antialias=True)
        pca_maps = np.random.rand(num_temporal, PATCHES_PER_SIDE, PATCHES_PER_SIDE, 3).astype(np.float32)

        output_path = str(tmp_path / "test_output.mp4")
        render_video(original_frames, pca_maps, num_temporal, output_path, fps=8)

        assert os.path.isfile(output_path)
        assert os.path.getsize(output_path) > 0

    def test_video_has_correct_frame_count(self, synthetic_video, tmp_path):
        num_frames = 8
        frames = load_video_frames(synthetic_video, num_frames=num_frames)
        num_temporal = num_frames // TUBELET_SIZE
        import torchvision.transforms.functional as TF
        original_frames = TF.resize(frames, [IMG_SIZE, IMG_SIZE], antialias=True)
        pca_maps = np.random.rand(num_temporal, PATCHES_PER_SIDE, PATCHES_PER_SIDE, 3).astype(np.float32)

        output_path = str(tmp_path / "test_frames.mp4")
        render_video(original_frames, pca_maps, num_temporal, output_path, fps=8)

        # Verify frame count by reading back
        container = av.open(output_path)
        decoded = list(container.decode(video=0))
        container.close()
        assert len(decoded) == num_frames

    def test_video_is_double_width(self, synthetic_video, tmp_path):
        frames = load_video_frames(synthetic_video, num_frames=8)
        num_temporal = 8 // TUBELET_SIZE
        import torchvision.transforms.functional as TF
        original_frames = TF.resize(frames, [IMG_SIZE, IMG_SIZE], antialias=True)
        pca_maps = np.random.rand(num_temporal, PATCHES_PER_SIDE, PATCHES_PER_SIDE, 3).astype(np.float32)

        output_path = str(tmp_path / "test_width.mp4")
        render_video(original_frames, pca_maps, num_temporal, output_path, fps=8)

        container = av.open(output_path)
        stream = container.streams.video[0]
        assert stream.width == IMG_SIZE * 2
        assert stream.height == IMG_SIZE
        container.close()


class TestExportFeatures:
    def _make_mock_data(self, synthetic_video, num_frames=8):
        """Helper: load video, create mock features and original_frames."""
        import torchvision.transforms.functional as TF
        frames = load_video_frames(synthetic_video, num_frames=num_frames)
        original_frames = TF.resize(frames, [IMG_SIZE, IMG_SIZE], antialias=True)
        num_temporal = frames.shape[0] // TUBELET_SIZE
        n_tokens = num_temporal * PATCHES_PER_SIDE * PATCHES_PER_SIDE
        features = torch.randn(1, n_tokens, 768)
        return features, original_frames, num_temporal

    def test_creates_files(self, synthetic_video, tmp_path):
        features, original_frames, num_temporal = self._make_mock_data(synthetic_video)
        export_dir = str(tmp_path / "export")
        export_features(features, original_frames, num_temporal, export_dir, num_components=8)

        assert os.path.isfile(os.path.join(export_dir, "meta.json"))
        assert os.path.isfile(os.path.join(export_dir, "pca_features.bin"))
        assert os.path.isfile(os.path.join(export_dir, "pca_transform.json"))
        assert os.path.isdir(os.path.join(export_dir, "frames"))

    def test_meta_format(self, synthetic_video, tmp_path):
        features, original_frames, num_temporal = self._make_mock_data(synthetic_video)
        export_dir = str(tmp_path / "export")
        export_features(features, original_frames, num_temporal, export_dir, num_components=8)

        import json
        with open(os.path.join(export_dir, "meta.json")) as f:
            meta = json.load(f)
        assert meta["num_temporal"] == num_temporal
        assert meta["h_patches"] == PATCHES_PER_SIDE
        assert meta["w_patches"] == PATCHES_PER_SIDE
        assert meta["num_components"] == 8
        assert meta["num_frames"] == 8

    def test_features_binary_size(self, synthetic_video, tmp_path):
        num_components = 8
        features, original_frames, num_temporal = self._make_mock_data(synthetic_video)
        export_dir = str(tmp_path / "export")
        export_features(features, original_frames, num_temporal, export_dir, num_components=num_components)

        bin_path = os.path.join(export_dir, "pca_features.bin")
        expected_size = num_temporal * PATCHES_PER_SIDE * PATCHES_PER_SIDE * num_components * 4  # float32
        assert os.path.getsize(bin_path) == expected_size

    def test_frames_count(self, synthetic_video, tmp_path):
        features, original_frames, num_temporal = self._make_mock_data(synthetic_video)
        export_dir = str(tmp_path / "export")
        export_features(features, original_frames, num_temporal, export_dir, num_components=8)

        frames_dir = os.path.join(export_dir, "frames")
        jpgs = [f for f in os.listdir(frames_dir) if f.endswith(".jpg")]
        assert len(jpgs) == 8  # num_frames

    def test_transform_has_variance(self, synthetic_video, tmp_path):
        features, original_frames, num_temporal = self._make_mock_data(synthetic_video)
        export_dir = str(tmp_path / "export")
        export_features(features, original_frames, num_temporal, export_dir, num_components=8)

        import json
        with open(os.path.join(export_dir, "pca_transform.json")) as f:
            transform = json.load(f)
        assert len(transform["eigenvalues"]) == 8
        assert len(transform["explained_variance_ratio"]) == 8
        assert sum(transform["explained_variance_ratio"]) > 0.5  # should explain most variance
