"""Redraw saved map NPZ files with current colors without loading a model."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from evaluation_outputs import (save_ht_classification_maps,
                                save_ip_classification_maps,
                                save_lk_classification_maps,
                                save_up_classification_maps)


def replot_file(path, output_dir):
    path = Path(path)
    prefix = path.name.split('_')[0]
    configurations = {
        'HT': (12, 15, save_ht_classification_maps),
        'IP': (8, 16, save_ip_classification_maps),
        'LK': (8, 9, save_lk_classification_maps),
        'UP': (8, 9, save_up_classification_maps),
    }
    if prefix not in configurations:
        raise ValueError('Unrecognized dataset prefix: {}'.format(path.name))
    n_ways, total_classes, save = configurations[prefix]
    known = list(range(1, n_ways + 1))
    unknown = list(range(n_ways + 1, total_classes + 1))
    with np.load(path, allow_pickle=False) as arrays:
        # Refuse another split rather than change its saved predictions/labels.
        if 'class_names' in arrays and len(arrays['class_names']) != n_ways + 2:
            raise ValueError('{} uses a different class split; rerun that experiment '
                             'with the intended split before redrawing.'.format(path))
        for key, expected in [('known_classes', known), ('unknown_classes', unknown)]:
            if key in arrays and not np.array_equal(arrays[key], expected):
                raise ValueError('{} has incompatible {}.'.format(path, key))
        gt = arrays['original_ground_truth'] if 'original_ground_truth' in arrays else arrays['ground_truth']
        x_train, y_train = np.nonzero(arrays['support_mask'])
        coordinates = [arrays['x_test'], arrays['y_test'], x_train, y_train]
        model_mode = str(arrays['model_mode']) if 'model_mode' in arrays else ''
        base_mode = model_mode.removesuffix('_dpr')
        if base_mode not in ('combined', 'bpu_only', 'meta_only', 'baseline'):
            raise ValueError('{} has no recognized saved model mode.'.format(path))
        args = SimpleNamespace(use_bayesian_proto=(base_mode in ('combined', 'bpu_only')),
                               use_meta_fusion=(base_mode in ('combined', 'meta_only')),
                               use_distribution_refine=model_mode.endswith('_dpr'),
                               n_ways=n_ways, known_classes=known,
                               unknown_classes=unknown, map_output_dir=str(output_dir))
        dataset_name = {'HT': 'Houston', 'IP': 'IndianPines',
                        'LK': 'LongKou', 'UP': 'PaviaU'}[prefix]
        destination = Path(output_dir) / 'combined_ablation' / model_mode / '{}_seed{}_OA{:.2f}'.format(
            dataset_name, int(arrays['seed']), 100 * float(arrays['best_oa']))
        if destination.resolve() == path.parent.resolve():
            raise ValueError('Use a separate output directory to retain the original files.')
        return save(arrays['test_prediction'], arrays['test_label'], gt,
                    coordinates, float(arrays['best_oa']), args, int(arrays['seed']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='One *_map_data.npz file or a directory to search recursively.')
    parser.add_argument('--output_dir', type=Path, default=Path(__file__).resolve().parent / 'outputs_bpu_metafusion_dpr' / 'classification_recolored')
    args = parser.parse_args()
    files = sorted(args.input.rglob('*_map_data.npz')) if args.input.is_dir() else [args.input]
    if not files:
        parser.error('No *_map_data.npz files found.')
    for path in files:
        replot_file(path, args.output_dir)


if __name__ == '__main__':
    main()
