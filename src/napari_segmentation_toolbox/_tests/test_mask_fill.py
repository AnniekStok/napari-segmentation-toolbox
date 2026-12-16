import numpy as np
import pytest

from napari_segmentation_toolbox.tool_widgets.mask_fill_widget import (
    MaskFillWidget,
    fill_mask_by_label_growth,
)


def test_fill_splits_gap_between_labels():
    """A gap between two labels is split down the middle."""
    labels = np.zeros((5, 10), dtype=np.uint16)
    labels[:, :2] = 1
    labels[:, 8:] = 2
    mask = np.zeros_like(labels, dtype=bool)
    mask[:, 2:8] = True

    result = fill_mask_by_label_growth(labels, mask)

    assert result.dtype == labels.dtype
    np.testing.assert_array_equal(result[:, :5], 1)
    np.testing.assert_array_equal(result[:, 5:], 2)
    # input is not modified
    assert np.all(labels[:, 2:8] == 0)


def test_fill_respects_mask_and_existing_labels():
    labels = np.zeros((7, 8), dtype=np.uint8)
    labels[6, 0] = 1
    labels[6, 7] = 2
    labels[0, 3] = 3
    mask = np.zeros_like(labels)
    mask[6, :] = 1  # horizontal corridor only
    mask[0, 3] = 1  # mask overlapping an existing label

    result = fill_mask_by_label_growth(labels, mask)

    # pixels outside the mask are untouched
    np.testing.assert_array_equal(result[mask == 0], labels[mask == 0])
    # existing labels are not overwritten
    assert result[0, 3] == 3
    # label 3 cannot reach the corridor through the mask
    np.testing.assert_array_equal(result[6], [1, 1, 1, 1, 2, 2, 2, 2])


def test_fill_unreachable_mask_stays_empty():
    labels = np.zeros((5, 5), dtype=np.uint16)
    labels[0, 0] = 1
    mask = np.zeros_like(labels)
    mask[3:, 3:] = 1  # not connected to any label

    result = fill_mask_by_label_growth(labels, mask)
    np.testing.assert_array_equal(result, labels)


def test_fill_uses_spacing():
    """With anisotropic spacing, the label that is physically closer wins."""
    labels = np.zeros((5, 5), dtype=np.uint16)
    labels[0, 2] = 1  # 2 pixels away along axis 0
    labels[2, 0] = 2  # 2 pixels away along axis 1
    mask = np.zeros_like(labels)
    mask[0:3, 2] = 1
    mask[2, 0:3] = 1

    # axis 0 pixels are large: label 2 (along axis 1) is closer to (2, 2)
    result = fill_mask_by_label_growth(labels, mask, spacing=(5.0, 1.0))
    assert result[2, 2] == 2
    # axis 1 pixels are large: label 1 (along axis 0) is closer to (2, 2)
    result = fill_mask_by_label_growth(labels, mask, spacing=(1.0, 5.0))
    assert result[2, 2] == 1


def test_fill_3d_fills_all_mask_pixels():
    rng = np.random.default_rng(0)
    labels = np.zeros((10, 20, 20), dtype=np.uint16)
    for label in range(1, 6):
        z, y, x = rng.integers(0, [10, 20, 20])
        labels[z, y, x] = label
    mask = np.ones_like(labels)

    result = fill_mask_by_label_growth(labels, mask)
    assert np.all(result > 0)
    assert set(np.unique(result)) == {1, 2, 3, 4, 5}


@pytest.mark.parametrize("all_time_points", [False, True])
def test_mask_fill_widget_4d(make_napari_viewer, qtbot, all_time_points):
    viewer = make_napari_viewer()
    labels = np.zeros((2, 3, 5, 10), dtype=np.uint16)
    labels[..., :2] = 1
    labels[..., 8:] = 2
    mask = np.zeros((3, 5, 10), dtype=np.uint8)
    mask[..., 2:8] = 1

    viewer.add_labels(mask, name="mask")
    labels_layer = viewer.add_labels(labels, name="labels")

    widget = MaskFillWidget(viewer)
    qtbot.addWidget(widget)
    viewer.layers.selection.active = viewer.layers["mask"]
    viewer.layers.selection.active = labels_layer
    widget.mask_dropdown.setCurrentText("mask")

    assert widget.layer is labels_layer
    assert widget.mask_layer is viewer.layers["mask"]
    assert widget.run_btn.isEnabled()
    assert widget.stack_checkbox.isEnabled()

    widget.stack_checkbox.setChecked(all_time_points)
    widget._fill_mask()

    result = viewer.layers["labels_filled"].data
    assert np.all(result[0] > 0)
    assert np.all(result[1] > 0) == all_time_points
    # original layer is unchanged
    assert np.all(labels_layer.data[..., 2:8] == 0)
