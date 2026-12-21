import numpy as np
import pytest

from augraphy.base.augmentationpipeline import AugraphyPipeline


@pytest.mark.parametrize("batch_size", [2, 5])
def test_batch_keeps_images_paired_with_masks(batch_size, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    labels = np.arange(1, batch_size + 1, dtype=np.uint8)
    masks = np.broadcast_to(labels[:, None, None], (batch_size, 32, 40)).copy()
    images = np.repeat((masks * 25)[:, None], 3, axis=1)
    pipeline = AugraphyPipeline(mask=masks, overlay_type="normal", overlay_alpha=1)

    output, output_masks, keypoints, boxes = pipeline.augment(images)

    assert isinstance(output, np.ndarray)
    np.testing.assert_array_equal(output, images)
    np.testing.assert_array_equal(output_masks, masks)
    assert keypoints == [None] * batch_size
    assert boxes == [None] * batch_size


def test_empty_annotated_batch_returns_array():
    images = np.empty((0, 3, 32, 40), dtype=np.uint8)
    pipeline = AugraphyPipeline(mask=np.empty((0, 32, 40), dtype=np.uint8))

    output = pipeline.augment(images)

    assert isinstance(output, np.ndarray)
    assert output.dtype == images.dtype
    assert output.shape == images.shape
