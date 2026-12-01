"""RUGD dataset for semantic segmentation.

Masks are decoded from RUGD's RGB colormap annotations into class-id maps via
``navigation.rugd_labels``.  The previous implementation read the annotation PNG
directly, which yields an ``(H, W, 3)`` colour array and silently corrupts every
label; see ``navigation/rugd_labels.py`` for the full explanation.
"""

import os

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset

from navigation.rugd_labels import RUGD_CLASS_NAMES, decode_annotation, load_annotation

# Original 1-indexed RUGD ids (1..24) -> contiguous 0-indexed training ids.
# "void" (id 0) is background and is ignored by the loss.
RUGD_NUM_CLASSES = 24
IGNORE_INDEX = 255


def build_rugd_label_map():
    """Map raw RUGD class ids to contiguous training ids (1..24 -> 0..23).

    Superseded by the split-aware map built in ``scripts/train.py``; kept so
    older notebooks/experiments importing it keep working.
    """
    return {raw_id: raw_id - 1 for raw_id in range(1, RUGD_NUM_CLASSES + 1)}


def build_void_aware_label_map(ignore_index=IGNORE_INDEX):
    """Map raw RUGD ids to training ids while keeping void out of the targets.

    ``void`` (raw id 0) is background, not a navigable class.  It must decode to
    ``ignore_index`` so it never becomes a training target.  Using
    :func:`build_rugd_label_map` for the same job would map ``0 -> -1``, which
    wraps around to the last class and silently trains void as a real class.
    """
    label_map = {raw_id: raw_id - 1 for raw_id in range(1, RUGD_NUM_CLASSES + 1)}
    label_map[0] = ignore_index
    return label_map


def read_split_file(file_path):
    with open(file_path, "r", encoding="utf-8") as fp:
        return [line.strip() for line in fp if line.strip()]


class RUGDDataset(Dataset):
    """Semantic segmentation dataset over the RUGD video frames.

    ``ignore_index`` defaults to 255; the decoder emits 255 for any colour that
    is not in the official colormap, so unmapped pixels are excluded from the
    loss rather than being mislabelled.
    """

    def __init__(
        self,
        ids,
        img_dir,
        mask_dir,
        size=512,
        label_map=None,
        ignore_index=IGNORE_INDEX,
        decode_rgb=True,
        augment=False,
    ):
        self.ids = [sample.strip() for sample in ids if sample.strip()]
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.size = (size, size) if isinstance(size, int) else tuple(size)
        self.ignore_index = ignore_index
        self.decode_rgb = decode_rgb
        self.augment = augment

        self.img_tf = T.Compose(
            [
                T.Resize(self.size, interpolation=T.InterpolationMode.BILINEAR),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self.label_lookup = None

        if label_map is not None:
            max_label = max(label_map.keys()) if label_map else 0
            lookup = torch.full(
                (max(max_label + 1, ignore_index + 1),),
                fill_value=ignore_index,
                dtype=torch.long,
            )
            for src_label, dst_label in label_map.items():
                lookup[src_label] = dst_label
            self.label_lookup = lookup

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        name = self.ids[idx].replace("\\", "/")

        img = Image.open(os.path.join(self.img_dir, name)).convert("RGB")

        if self.decode_rgb:
            # Correct path: RGB colormap PNG -> (H, W) class ids.
            mask_array = load_annotation(
                os.path.join(self.mask_dir, name), ignore_index=self.ignore_index
            )
            mask = Image.fromarray(mask_array, mode="L")
        else:
            mask = Image.open(os.path.join(self.mask_dir, name))

        if self.augment:
            img, mask = self._augment(img, mask)

        img = self.img_tf(img)

        mask = np.array(mask.resize(self.size, resample=Image.NEAREST), dtype=np.int64)
        mask = torch.from_numpy(mask).long()

        if self.label_lookup is not None:
            safe = mask.clone()
            safe[safe == self.ignore_index] = 0  # keep ignore rows out of the LUT
            mapped = self.label_lookup[safe]
            mapped[mask == self.ignore_index] = self.ignore_index
            mask = mapped

        return img, mask

    @staticmethod
    def _augment(img, mask):
        """Geometric-only augmentation; photometric edits would break labels."""
        if torch.rand(1).item() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
        return img, mask

    def class_names(self):
        return rugd_class_names()


def rugd_class_names():
    """Human-readable names for the contiguous 0..23 training id space."""
    return [RUGD_CLASS_NAMES[i + 1] for i in range(RUGD_NUM_CLASSES)]
