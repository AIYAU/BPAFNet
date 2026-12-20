"""Houston MAT input for the existing merged-label few-shot protocol."""

from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy import sparse
from sklearn import preprocessing


def _read_array(path, preferred_keys, ndim, explicit_key=None):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("Missing Houston file: {}".format(path))
    content = sio.loadmat(str(path))

    def as_array(value):
        return value.toarray() if sparse.issparse(value) else np.asarray(value)

    def valid(value):
        return (value.ndim == ndim and np.issubdtype(value.dtype, np.number)
                and not np.iscomplexobj(value))

    if explicit_key is not None:
        if explicit_key not in content:
            raise KeyError("{} does not contain key {!r}. Available: {}".format(
                path.name, explicit_key, [k for k in content if not k.startswith('__')]))
        value = as_array(content[explicit_key])
        if not valid(value):
            raise ValueError("{}:{} must be a real numeric {}D array.".format(
                path.name, explicit_key, ndim))
        return value, explicit_key
    for key in preferred_keys:
        if key in content:
            value = as_array(content[key])
            if valid(value):
                return value, key
    candidates = [(k, as_array(v)) for k, v in content.items()
                  if not k.startswith('__')]
    candidates = [(k, v) for k, v in candidates if valid(v)]
    if len(candidates) != 1:
        raise ValueError(
            "Cannot uniquely select {}D data in {}. Candidates: {}. "
            "Use --ht_data_key / --ht_train_key / --ht_test_key.".format(
                ndim, path.name, [k for k, _ in candidates]))
    key, value = candidates[0]
    return value, key


def merge_houston_masks(train_mask, test_mask):
    """Union class-label maps, deduplicating same-class overlaps."""
    train_mask = np.asarray(train_mask)
    test_mask = np.asarray(test_mask)
    if train_mask.ndim != 2 or train_mask.shape != test_mask.shape:
        raise ValueError("Houston masks must be 2D and have identical spatial sizes.")
    for name, mask in (("mask_train", train_mask), ("mask_test", test_mask)):
        if (not np.all(np.isfinite(mask)) or
                not np.all(np.isin(mask, np.arange(16)))):
            raise ValueError("{} must contain integer class IDs 0..15.".format(name))
    overlap = (train_mask > 0) & (test_mask > 0)
    if np.any(overlap & (train_mask != test_mask)):
        raise ValueError("Houston train/test masks assign different classes to an overlapping pixel.")
    merged = np.maximum(train_mask, test_mask).astype(np.int64)
    classes = np.unique(merged[merged > 0])
    if np.array_equal(classes, np.array([1])):
        raise ValueError("Houston masks appear binary; class-label maps are required.")
    if not np.array_equal(classes, np.arange(1, 16)):
        raise ValueError("Expected Houston classes 1..15; found {}.".format(classes.tolist()))
    return merged


def load_houston_data(image_file, train_label_file, args):
    """Union both label maps, then use the original random five-shot loader.

    The supplied fixed train/test split is not preserved. Labels stay 1..15;
    dataset.py merges original unknown classes 13..15 into internal label 12.
    """
    test_label_file = Path(train_label_file).with_name("mask_test.mat")
    cube, data_key = _read_array(
        image_file, ["data", "Houston", "houston", "Houston2013", "HSI", "hsi"],
        3, getattr(args, "ht_data_key", None))
    train_mask, train_key = _read_array(
        train_label_file, ["mask_train", "TRLabel", "train_gt", "label_train", "train_mask", "train"],
        2, getattr(args, "ht_train_key", None))
    test_mask, test_key = _read_array(
        test_label_file, ["mask_test", "TELabel", "test_gt", "label_test", "test_mask", "test"],
        2, getattr(args, "ht_test_key", None))
    ground_truth = merge_houston_masks(train_mask, test_mask)
    if cube.shape[:2] != ground_truth.shape:
        matches = [axes for axes in ((1, 2, 0), (0, 2, 1))
                   if (cube.shape[axes[0]], cube.shape[axes[1]]) == ground_truth.shape]
        if len(matches) != 1:
            raise ValueError("Houston image spatial dimensions do not match its masks.")
        cube = np.transpose(cube, matches[0])
    if cube.shape[2] < args.spectral_size:
        raise ValueError("Houston has {} bands, fewer than the configured {}.".format(
            cube.shape[2], args.spectral_size))
    if not np.all(np.isfinite(cube)):
        raise ValueError("Houston image contains nonfinite values.")
    counts = np.bincount(ground_truth.ravel(), minlength=16)
    for class_id in args.known_classes:
        if counts[class_id] <= args.test_lsample_num_per_class:
            raise ValueError("Houston class {} needs more than {} labeled pixels.".format(
                class_id, args.test_lsample_num_per_class))
    # Keep the original whole-image per-band standardization.
    cube = cube.astype(np.float32)
    scaled = preprocessing.scale(cube.reshape(-1, cube.shape[2])).reshape(cube.shape)
    print("HT MAT keys: image={}, train={}, test={}".format(data_key, train_key, test_key))
    print("HT split: merged_resample; union of both masks, {} shots per known class; "
          "official train/test split is not preserved.".format(args.test_lsample_num_per_class))
    print("HT image shape={}, input bands={}, known={}, unknown={}; labeled counts={}".format(
        cube.shape, args.spectral_size, args.known_classes, args.unknown_classes,
        counts[1:].tolist()))
    return scaled, ground_truth
