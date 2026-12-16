import napari
import numpy as np
from napari.layers import Image, Labels
from qtpy.QtWidgets import (
    QCheckBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)
from scipy.ndimage import distance_transform_edt
from skimage.segmentation import watershed

from napari_segmentation_toolbox.helpers.base_tool_widget import BaseToolWidget
from napari_segmentation_toolbox.helpers.layer_dropdown import LayerDropdown
from napari_segmentation_toolbox.helpers.process_actions_helpers import (
    process_action,
)


def fill_mask_by_label_growth(
    labels: np.ndarray,
    mask: np.ndarray,
    spacing: tuple[float, ...] | None = None,
) -> np.ndarray:
    """Grow all labels simultaneously into the unlabeled pixels of a mask.

    Every unlabeled pixel inside the mask is claimed by the label that reaches it
    first when all labels expand at the same speed. Existing labels are never
    overwritten. Mask pixels that cannot be reached from any label through the mask
    remain 0.

    Args:
        labels (np.ndarray): label image (2D or 3D).
        mask (np.ndarray): binary mask of the same shape.
        spacing (tuple[float, ...], optional): pixel size per axis, used to compute
            distances in physical units for anisotropic data.

    Returns:
        np.ndarray: label image with the mask filled, same dtype as `labels`.
    """

    labels = np.asarray(labels)
    mask = np.asarray(mask) > 0
    if mask.shape != labels.shape:
        raise ValueError(
            f"Mask shape {mask.shape} does not match labels shape {labels.shape}"
        )

    free = mask & (labels == 0)
    if not free.any() or not (labels > 0).any():
        return labels.copy()

    if spacing is not None:
        spacing = tuple(spacing)[-labels.ndim :]

    # flooding priority: distance from each background pixel to the nearest label
    distance = distance_transform_edt(labels == 0, sampling=spacing)
    grown = watershed(distance, markers=labels, mask=free | (labels > 0))

    result = labels.copy()
    result[free] = grown[free]
    return result


class MaskFillWidget(BaseToolWidget):
    """Widget to fill a mask by growing the labels of the active labels layer in
    competition with each other."""

    def __init__(
        self, viewer: "napari.viewer.Viewer", layer_type=(napari.layers.Labels)
    ) -> None:
        super().__init__(viewer, layer_type)

        self.mask_layer = None

        box = QGroupBox("Distance based flooding within mask")
        box_layout = QVBoxLayout()

        info = QLabel(
            "Grow all labels of the active labels layer simultaneously within the mask."
        )
        info.setWordWrap(True)
        box_layout.addWidget(info)

        mask_layout = QHBoxLayout()
        mask_layout.addWidget(QLabel("Mask"))
        self.mask_dropdown = LayerDropdown(self.viewer, (Labels, Image))
        self.mask_dropdown.layer_changed.connect(self._update_mask)
        mask_layout.addWidget(self.mask_dropdown)
        box_layout.addLayout(mask_layout)

        self.stack_checkbox = QCheckBox(
            "Apply 3D mask to all time points in 4D array"
        )
        self.stack_checkbox.setEnabled(False)
        box_layout.addWidget(self.stack_checkbox)

        self.run_btn = QPushButton("Fill mask")
        self.run_btn.clicked.connect(self._fill_mask)
        box_layout.addWidget(self.run_btn)

        self.update_status.connect(self._update_buttons)
        self._update_mask(self.mask_dropdown.currentText())

        box.setLayout(box_layout)
        layout = QVBoxLayout()
        layout.addWidget(box)
        self.setLayout(layout)

    def _update_mask(self, selected_layer: str) -> None:
        """Update the mask layer"""

        if selected_layer == "" or selected_layer not in self.viewer.layers:
            self.mask_layer = None
        else:
            self.mask_layer = self.viewer.layers[selected_layer]
        self._update_buttons()

    def _update_buttons(self) -> None:
        """Update the button and checkbox state"""

        active = self.layer is not None and self.mask_layer is not None
        self.run_btn.setEnabled(active)

        stack = (
            active and self.layer.data.ndim == self.mask_layer.data.ndim + 1
        )
        self.stack_checkbox.setEnabled(stack)
        if not stack:
            self.stack_checkbox.setChecked(False)

    def _has_time_axis(self) -> bool:
        """Whether the first axis of the labels layer is time"""

        if self.layer.data.ndim == 4:
            return True
        dims = self.layer.metadata.get("dimensions")
        return dims is not None and "T" in dims

    def _fill_mask(self) -> None:
        """Fill the mask by competitive label growth and add the result as a new
        labels layer. Time points are processed independently."""

        labels_shape = self.layer.data.shape
        mask_shape = self.mask_layer.data.shape
        action = fill_mask_by_label_growth

        if (
            len(labels_shape) == len(mask_shape) + 1
            and labels_shape[1:] == mask_shape
        ):
            spacing = self.layer.scale[1:]
            indices = (
                range(labels_shape[0])
                if self.stack_checkbox.isChecked()
                else self.viewer.dims.current_step[0]
            )
            arr = process_action(
                img1=self.layer.data,
                img2=self.mask_layer.data,
                action=action,
                img1_index=indices,
                img2_index=None,
                basename=self.layer.name,
                spacing=spacing,
            )

        elif labels_shape == mask_shape:
            if self._has_time_axis():
                spacing = self.layer.scale[1:]
                indices = range(labels_shape[0])
            else:
                spacing = self.layer.scale
                indices = None
            arr = process_action(
                img1=self.layer.data,
                img2=self.mask_layer.data,
                action=action,
                img1_index=indices,
                img2_index=indices,
                basename=self.layer.name,
                spacing=spacing,
            )

        else:
            msg = QMessageBox()
            msg.setWindowTitle("Images do not have compatible shapes")
            msg.setText(
                "Please provide a mask with the same shape as the labels, or a 3D mask "
                "for a 4D labels layer."
            )
            msg.setIcon(QMessageBox.Information)
            msg.setStandardButtons(QMessageBox.Ok)
            msg.exec_()
            return

        if arr is not None:
            self.layer = self.viewer.add_labels(
                arr,
                name=self.layer.name + "_filled",
                scale=self.layer.scale,
            )
