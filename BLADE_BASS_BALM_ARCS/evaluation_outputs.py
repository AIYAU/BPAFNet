"""Extra reporting and IP/UP maps; no model, training or prediction changes."""

from pathlib import Path

import numpy as np


def open_set_metrics(label, prediction, n_ways):
    """Return (HOS, UnKnownAcc) as fractions in [0, 1].

    Existing dataset/model labels: known=0..n_ways-1, unknown=n_ways.
    OS* is mean recall over the known classes (including unknown rejections
    as errors). UnKnownAcc is recall of the merged unknown class.
    Undefined metrics are NaN; a defined zero/zero harmonic mean is zero.
    """
    label = np.asarray(label).reshape(-1)
    prediction = np.asarray(prediction).reshape(-1)
    if label.size == 0 or label.shape != prediction.shape:
        raise ValueError("Labels and predictions must be nonempty and aligned.")
    if n_ways < 1:
        raise ValueError("n_ways must be positive.")
    for values in (label, prediction):
        if not np.all(np.isin(values, np.arange(n_ways + 1))):
            raise ValueError("Expected known labels 0..n_ways-1 and unknown=n_ways.")
    recall = np.full(n_ways + 1, np.nan, dtype=np.float64)
    for class_id in range(n_ways + 1):
        mask = label == class_id
        if np.any(mask):
            recall[class_id] = np.mean(prediction[mask] == class_id)
    known_acc = np.mean(recall[:n_ways])
    unknown_acc = recall[n_ways]
    if not np.isfinite(known_acc) or not np.isfinite(unknown_acc):
        hos = float("nan")
    else:
        denominator = known_acc + unknown_acc
        hos = 2.0 * known_acc * unknown_acc / denominator if denominator else 0.0
    return float(hos), float(unknown_acc)


# Map IDs are one-based; 0 is always background/unplotted support pixels.
# Reference legend colors, sampled from the supplied figures.
# Background stays black and merged unknown stays white.
UP_PALETTE = np.array([
    [0, 0, 0],          # background
    [230, 19, 26],      # 1 Asphalt: red
    [104, 183, 45],     # 2 Meadows: green
    [27, 72, 157],      # 3 Gravel: blue
    [237, 233, 55],     # 4 Trees: yellow
    [111, 198, 212],    # 5 Painted metal sheets: cyan
    [170, 82, 154],     # 6 Bare soil: purple
    [166, 45, 92],      # 7 Bitumen: magenta
    [41, 133, 85],      # 8 Self-blocking bricks: dark green
    [255, 255, 255],     # 9 Shadows (Unknown)
], dtype=np.uint8)

UP_CLASS_NAMES = [
    "Background", "Asphalt", "Meadows", "Gravel", "Trees",
    "Painted metal sheets", "Bare soil", "Bitumen",
    "Self-blocking bricks", "Shadows (Unknown)",
]


IP_PALETTE = np.array([
    [0, 0, 0], [230, 19, 26], [104, 183, 45], [27, 72, 157],
    [237, 233, 55], [111, 198, 212], [170, 82, 154], [166, 45, 92],
    [41, 133, 85], [255, 255, 255],  # 9 = merged original classes 9..16
], dtype=np.uint8)

IP_CLASS_NAMES = [
    "Background", "Alfalfa", "Corn-notill", "Corn-mintill", "Corn",
    "Grass-pasture", "Grass-trees", "Grass-pasture-mowed", "Hay-windrowed",
    "Unknown (classes 9-16)",
]


HT_PALETTE = np.array([
    [0, 0, 0], [230, 19, 26], [104, 183, 45], [27, 72, 157],
    [237, 233, 55], [111, 198, 212], [170, 82, 154], [166, 45, 92],
    [41, 133, 85], [111, 69, 152],  # Road: violet, as in HT reference
    # Reference has only nine known classes; retain all twelve in our split.
    [255, 140, 0], [150, 150, 150], [0, 128, 128],
    [255, 255, 255],  # 13 = merged original classes 13..15
], dtype=np.uint8)

HT_CLASS_NAMES = [
    "Background", "Healthy grass", "Stressed grass", "Synthetic grass",
    "Trees", "Soil", "Water", "Residential", "Commercial", "Road",
    "Highway", "Railway", "Parking Lot 1", "Unknown (classes 13-15)",
]


LK_PALETTE = np.array([
    [0, 0, 0], [230, 19, 26], [104, 183, 45], [27, 72, 157],
    [237, 233, 55], [111, 198, 212], [170, 82, 154], [166, 45, 92],
    [41, 133, 85], [255, 255, 255],
], dtype=np.uint8)

LK_CLASS_NAMES = [
    "Background", "Corn", "Cotton", "Sesame", "Broad-leaf soybean",
    "Narrow-leaf soybean", "Rice", "Water", "Roads and houses",
    "Mixed weed (Unknown)",
]


def build_lk_maps(prediction, ground_truth, indices):
    return _build_maps(prediction, ground_truth, indices, 9, "LK")


def build_ht_maps(prediction, ground_truth, indices):
    ground_truth = _merge_unknown_ground_truth(ground_truth, [13, 14, 15], 12)
    return _build_maps(prediction, ground_truth, indices, 13, "HT")


def build_up_maps(prediction, ground_truth, indices):
    return _build_maps(prediction, ground_truth, indices, 9, "UP")


def build_ip_maps(prediction, ground_truth, indices):
    ground_truth = _merge_unknown_ground_truth(ground_truth, list(range(9, 17)), 8)
    return _build_maps(prediction, ground_truth, indices, 9, "IP")


def _merge_unknown_ground_truth(ground_truth, unknown_classes, n_ways):
    """Keep raw GT intact; use one-based n_ways+1 for unknown map pixels."""
    merged = np.asarray(ground_truth).copy()
    merged[np.isin(merged, unknown_classes)] = n_ways + 1
    return merged


def _build_maps(prediction, ground_truth, indices, class_num, dataset_title):
    """Reconstruct predictions in the exact unshuffled image coordinates.

    Test-only map leaves support pixels black. The optional support-filled
    map uses their observed labels, explicitly for display, never evaluation.
    """
    ground_truth = np.asarray(ground_truth)
    prediction = np.asarray(prediction).reshape(-1)
    if ground_truth.ndim != 2 or not np.all(np.isin(ground_truth, np.arange(class_num + 1))):
        raise ValueError("{} ground truth must be 2D with IDs 0..{}.".format(
            dataset_title, class_num))
    if not np.all(np.isin(prediction, np.arange(class_num))):
        raise ValueError("{} predictions must have zero-based IDs 0..{}.".format(
            dataset_title, class_num - 1))
    x_test, y_test, x_train, y_train = [np.asarray(v, dtype=np.int64) for v in indices]
    if len(x_test) != len(y_test) or len(x_test) != len(prediction):
        raise ValueError("Test coordinates and predictions are not aligned.")
    if len(x_train) != len(y_train):
        raise ValueError("Support coordinates are not aligned.")
    for rows, cols in ((x_test, y_test), (x_train, y_train)):
        if (np.any(rows < 0) or np.any(rows >= ground_truth.shape[0]) or
                np.any(cols < 0) or np.any(cols >= ground_truth.shape[1])):
            raise ValueError("Map coordinates are outside the original image.")
    prediction_map = np.zeros(ground_truth.shape, dtype=np.uint8)
    test_mask = np.zeros(ground_truth.shape, dtype=bool)
    support_mask = np.zeros(ground_truth.shape, dtype=bool)
    test_mask[x_test, y_test] = True
    support_mask[x_train, y_train] = True
    if np.any(test_mask & support_mask):
        raise ValueError("Test and support coordinates must not overlap.")
    if np.any(ground_truth[test_mask | support_mask] == 0):
        raise ValueError("Only annotated pixels may be plotted.")
    prediction_map[x_test, y_test] = prediction + 1
    support_filled_map = prediction_map.copy()
    support_filled_map[x_train, y_train] = ground_truth[x_train, y_train]
    return prediction_map, support_filled_map, test_mask, support_mask


def save_up_classification_maps(prediction, label, ground_truth, indices, oa, args, seed):
    return _save_classification_maps(prediction, label, ground_truth, indices,
                                     oa, args, seed, UP_PALETTE, UP_CLASS_NAMES,
                                     "PaviaU", "UP")


def save_ip_classification_maps(prediction, label, ground_truth, indices, oa, args, seed):
    return _save_classification_maps(prediction, label, ground_truth, indices,
                                     oa, args, seed, IP_PALETTE, IP_CLASS_NAMES,
                                     "IndianPines", "IP")


def save_ht_classification_maps(prediction, label, ground_truth, indices, oa, args, seed):
    return _save_classification_maps(prediction, label, ground_truth, indices,
                                     oa, args, seed, HT_PALETTE, HT_CLASS_NAMES,
                                     "Houston", "HT")


def save_lk_classification_maps(prediction, label, ground_truth, indices, oa, args, seed):
    return _save_classification_maps(prediction, label, ground_truth, indices,
                                     oa, args, seed, LK_PALETTE, LK_CLASS_NAMES,
                                     "LongKou", "LK")


def _save_classification_maps(prediction, label, ground_truth, indices, oa, args,
                              seed, palette, class_names, dataset_name, prefix):
    """Save best-OA test maps, reference GT, comparison and reproducible arrays."""
    from matplotlib import image as mpl_image
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.font_manager import FontProperties, findfont
    from matplotlib.patches import Patch

    original_ground_truth = np.asarray(ground_truth)
    ground_truth = _merge_unknown_ground_truth(
        original_ground_truth, args.unknown_classes, args.n_ways)
    class_num = len(palette) - 1
    pred_map, support_map, test_mask, support_mask = _build_maps(
        prediction, ground_truth, indices, class_num, prefix)
    x_test, y_test = [np.asarray(v, dtype=np.int64) for v in indices[:2]]
    label = np.asarray(label).reshape(-1)
    if not np.array_equal(label + 1, np.asarray(ground_truth)[x_test, y_test]):
        raise ValueError("Test label order does not match the image coordinates.")
    use_bpu = getattr(args, 'use_bayesian_proto', False)
    use_meta = getattr(args, 'use_meta_fusion', False)
    model_mode = ('combined' if use_meta else 'bpu_only') if use_bpu else (
        'meta_only' if use_meta else 'baseline')
    model_title = {
        'combined': 'Baseline + BPU + MetaFusion',
        'bpu_only': 'Baseline + BPU',
        'meta_only': 'Baseline + MetaFusion',
        'baseline': 'Baseline',
    }[model_mode]
    if getattr(args, 'use_distribution_refine', False):
        model_mode += '_dpr'
        model_title += ' + Distribution Prototype Refinement'
    output_dir = Path(args.map_output_dir) / "combined_ablation" / model_mode / (
        "{}_seed{}_OA{:.2f}".format(dataset_name, seed, 100 * oa))
    output_dir.mkdir(parents=True, exist_ok=True)
    gt_rgb = palette[np.asarray(ground_truth, dtype=np.int64)]
    pred_rgb = palette[pred_map]
    for name, rgb in (
            (prefix + "_ground_truth.png", gt_rgb),
            (prefix + "_prediction.png", pred_rgb),
            (prefix + "_prediction_support_filled.png", palette[support_map])):
        # Exact image size, no axes, padding, interpolation or rotation.
        mpl_image.imsave(str(output_dir / name), rgb)

    try:
        findfont(FontProperties(family="Times New Roman"), fallback_to_default=False)
        font_family = "Times New Roman"
    except ValueError:
        font_family = "DejaVu Serif"
    if prefix == "HT":
        figure_size = (12.0, 8.0)
    else:
        figure_size = (11.5, 7.8) if prefix == "IP" else (9.5, 9.0)
    fig = Figure(figsize=figure_size, dpi=300)
    FigureCanvasAgg(fig)
    for position, rgb, title in (
            (1, gt_rgb, "(a) Ground truth"),
            (2, pred_rgb, "(b) {}".format(model_title))):
        ax = fig.add_subplot(2, 1, position) if prefix == "HT" else fig.add_subplot(1, 2, position)
        ax.imshow(rgb, interpolation="nearest")
        ax.set_axis_off()
        ax.set_title(title, fontfamily=font_family, fontsize=13)
    if prefix == "HT":
        fig.subplots_adjust(left=0.02, right=0.98, top=0.96, bottom=0.22, hspace=0.22)
    else:
        fig.subplots_adjust(left=0.02, right=0.98, top=0.96,
                            bottom=0.30 if prefix == "IP" else 0.19, wspace=0.12)
    handles = [Patch(facecolor=palette[i] / 255.0, edgecolor="0.5",
                     label=class_names[i]) for i in range(1, class_num + 1)]
    fig.legend(handles=handles, loc="lower center", ncol=5 if prefix == "HT" else 3, frameon=False,
               prop={"family": font_family, "size": 9 if prefix in ("IP", "HT") else 10})
    fig.savefig(str(output_dir / (prefix + "_comparison.png")), dpi=300)
    fig.savefig(str(output_dir / (prefix + "_comparison.pdf")))
    fig.clear()

    np.savez_compressed(
        str(output_dir / (prefix + "_map_data.npz")),
        ground_truth=np.asarray(ground_truth),
        original_ground_truth=original_ground_truth,
        known_classes=np.asarray(args.known_classes, dtype=np.int64),
        unknown_classes=np.asarray(args.unknown_classes, dtype=np.int64),
        prediction_map=pred_map,
        support_filled_map=support_map, test_mask=test_mask, support_mask=support_mask,
        test_prediction=np.asarray(prediction), test_label=label,
        x_test=x_test, y_test=y_test, palette=palette,
        class_names=np.array(class_names), seed=seed, best_oa=oa,
        model_mode=model_mode)
    split_note = ("HT split: merged_resample; supplied train/test masks were "
                  "united and randomly re-split for few-shot evaluation.\n"
                  if prefix == "HT" else "")
    (output_dir / "map_notes.txt").write_text(
        split_note +
        "Original known classes: {}; original unknown classes: {}.\n".format(
            args.known_classes, args.unknown_classes) +
        "Original unknown classes share one evaluation/map label. "
        "NPZ ground_truth is merged; original_ground_truth retains raw IDs.\n" +
        "{prefix}_prediction.png / {prefix}_comparison: best-OA test predictions "
        "only; support pixels are black.\n"
        "{prefix}_prediction_support_filled.png: support pixels are filled with "
        "observed ground-truth labels FOR DISPLAY ONLY.\n"
        "Background is black; the unknown class is white.\n"
        "All metrics use test pixels only. Map IDs: 0=background, "
        "1..{classes}=classes.\n"
        "Raw test IDs: 0..{known_last}=known, {unknown}=unknown.\n"
        "Palette: evaluation_outputs.py; redraw from the saved NPZ.\n".format(
            prefix=prefix, classes=class_num, known_last=class_num - 2,
            unknown=class_num - 1), encoding="utf-8")
    print("{} classification maps saved to: {}".format(prefix, output_dir))
    return str(output_dir)
