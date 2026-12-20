"""WHU-Hi-LongKou input for the existing cross-domain few-shot pipeline."""

from pathlib import Path

import numpy as np
import scipy.io as sio
from sklearn import preprocessing


def resolve_longkou_files(directory):
    directory = Path(directory)
    folders = [directory] + [directory / name for name in (
        "LongKou", "LK", "WHU-Hi-LongKou", "WHU_Hi_LongKou")]
    for folder in folders:
        if not folder.is_dir():
            continue
        files = {p.name.lower(): p for p in folder.iterdir() if p.is_file()}
        for image_name, gt_name in (
                ("WHU_Hi_LongKou.mat", "WHU_Hi_LongKou_gt.mat"),
                ("LongKou.mat", "LongKou_gt.mat")):
            if image_name.lower() in files and gt_name.lower() in files:
                return str(files[image_name.lower()]), str(files[gt_name.lower()])
    raise FileNotFoundError(
        "LK requires WHU_Hi_LongKou.mat and WHU_Hi_LongKou_gt.mat in {} "
        "or a LongKou/LK subfolder. Set --lk_dir to their directory.".format(directory))


def _read_numeric_array(path, preferred_keys, ndim, explicit_key=None):
    content = sio.loadmat(str(path))
    arrays = {key: value for key, value in content.items()
              if not key.startswith('__') and isinstance(value, np.ndarray)
              and value.ndim == ndim and np.issubdtype(value.dtype, np.number)
              and not np.iscomplexobj(value)}
    if explicit_key is not None:
        if explicit_key not in arrays:
            raise ValueError("{}: {!r} is not a real numeric {}D array. Keys: {}".format(
                Path(path).name, explicit_key, ndim,
                [k for k in content if not k.startswith('__')]))
        return arrays[explicit_key], explicit_key
    for key in preferred_keys:
        if key in arrays:
            return arrays[key], key
    if len(arrays) == 1:
        key = next(iter(arrays))
        return arrays[key], key
    raise ValueError(
        "Cannot uniquely identify {}D data in {}. Candidates: {}. "
        "Use --lk_data_key or --lk_gt_key.".format(ndim, Path(path).name, list(arrays)))


def load_longkou_data(image_file, label_file, args):
    cube, image_key = _read_numeric_array(
        image_file, ["WHU_Hi_LongKou", "whu_hi_longkou", "LongKou", "data"],
        3, getattr(args, "lk_data_key", None))
    ground_truth, gt_key = _read_numeric_array(
        label_file, ["WHU_Hi_LongKou_gt", "whu_hi_longkou_gt", "LongKou_gt", "groundtruth", "label"],
        2, getattr(args, "lk_gt_key", None))
    if not np.all(np.isfinite(ground_truth)) or not np.all(np.isin(ground_truth, np.arange(10))):
        raise ValueError("LK ground truth must contain integer class IDs 0..9.")
    ground_truth = ground_truth.astype(np.int64)
    classes = np.unique(ground_truth[ground_truth > 0])
    if not np.array_equal(classes, np.arange(1, 10)):
        raise ValueError("Expected LK classes 1..9; found {}.".format(classes.tolist()))
    if cube.shape[:2] != ground_truth.shape:
        matches = [axes for axes in ((1, 2, 0), (0, 2, 1))
                   if (cube.shape[axes[0]], cube.shape[axes[1]]) == ground_truth.shape]
        if len(matches) != 1:
            raise ValueError("LK image spatial dimensions do not match its ground truth.")
        cube = np.transpose(cube, matches[0])
    if cube.shape[2] < args.spectral_size:
        raise ValueError("LK has {} bands; at least {} are required.".format(
            cube.shape[2], args.spectral_size))
    if not np.all(np.isfinite(cube)):
        raise ValueError("LK image contains nonfinite values.")
    counts = np.bincount(ground_truth.ravel(), minlength=10)
    if any(counts[c] <= args.test_lsample_num_per_class for c in args.known_classes):
        raise ValueError("Every known LK class needs more pixels than the support shot count.")
    # Retain the original whole-image per-band standardization.
    cube = cube.astype(np.float32)
    scaled = preprocessing.scale(cube.reshape(-1, cube.shape[2])).reshape(cube.shape)
    print("LK MAT keys: image={}, GT={}".format(image_key, gt_key))
    print("LK shape={}, input bands={}, known=1..8, unknown=9; labeled counts={}".format(
        cube.shape, args.spectral_size, counts[1:].tolist()))
    return scaled, ground_truth
