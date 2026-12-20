"""LK patches on demand; retain splits, sample order, augmentation and labels."""

import math

import numpy as np
from torch.utils.data import Dataset, DataLoader


class LongKouPatches(Dataset):
    def __init__(self, padded_image, ground_truth, flat_indices, patch_size):
        self.image = padded_image
        self.gt = ground_truth
        self.flat_indices = np.asarray(flat_indices, dtype=np.int64)
        self.patch_size = patch_size

    def __len__(self):
        return len(self.flat_indices)

    def __getitem__(self, index):
        row, col = divmod(int(self.flat_indices[index]), self.gt.shape[1])
        patch = self.image[row:row + self.patch_size,
                           col:col + self.patch_size, :]
        return patch.transpose(2, 0, 1).copy(), np.int64(self.gt[row, col] - 1)


def get_longkou_target_dataset(Data_Band_Scaler, GroundTruth, class_num,
                               shot_num_per_class, args):
    from dataset import matcifar, radiation_noise

    image = np.asarray(Data_Band_Scaler)[:, :, :args.spectral_size]
    gt = np.asarray(GroundTruth)
    half = (args.patch - 1) // 2
    padded = np.pad(image, ((half, half), (half, half), (0, 0)), mode='constant')
    train, test, da_train, DA_train = {}, {}, {}, {}
    # Keep the class order, per-class NumPy shuffles and augmentation repeats.
    for i in range(int(gt.max())):
        indices = np.flatnonzero(gt.ravel() == i + 1).tolist()
        np.random.shuffle(indices)
        repeats = math.ceil((200 - shot_num_per_class) / shot_num_per_class) + 1
        DA_train[i] = indices[:shot_num_per_class] * repeats
        if i + 1 in args.known_classes:
            train[i] = indices[:shot_num_per_class]
            da_train[i] = indices[:shot_num_per_class] * repeats
            test[i] = indices[shot_num_per_class:]
        else:
            test[i] = indices
    train_indices = sum([train[i] for i in range(int(gt.max()))
                         if i + 1 in args.known_classes], [])
    test_indices = sum([test[i] for i in range(int(gt.max()))], [])
    da_train_indices = sum([da_train[i] for i in range(int(gt.max()))
                            if i + 1 in args.known_classes], [])
    DA_train_indices = sum([DA_train[i] for i in range(int(gt.max()))], [])
    np.random.shuffle(test_indices)
    train_rows, train_cols = np.divmod(np.asarray(train_indices), gt.shape[1])
    test_rows, test_cols = np.divmod(np.asarray(test_indices), gt.shape[1])
    coordinates = [test_rows.tolist(), test_cols.tolist(),
                   train_rows.tolist(), train_cols.tolist()]
    support_loader = DataLoader(
        LongKouPatches(padded, gt, train_indices, args.patch),
        batch_size=class_num * shot_num_per_class, shuffle=False, num_workers=0)
    test_loader = DataLoader(
        LongKouPatches(padded, gt, test_indices, args.patch),
        batch_size=100, shuffle=False, num_workers=0)

    def build_augmented(flat_indices, label_offset):
        imdb = {
            'data': np.zeros([args.patch, args.patch, args.spectral_size, len(flat_indices)],
                             dtype=np.float32),
            'Labels': np.zeros(len(flat_indices), dtype=np.int64),
            'set': np.ones(len(flat_indices), dtype=np.int64),
        }
        for index, flat in enumerate(flat_indices):
            row, col = divmod(flat, gt.shape[1])
            patch = padded[row:row + args.patch, col:col + args.patch, :]
            imdb['data'][:, :, :, index] = radiation_noise(patch)
            imdb['Labels'][index] = gt[row, col]
        imdb['Labels'] += label_offset
        return imdb

    # Preserve the RNG call order: known episodic augmentation, then DA pool.
    episodic_imdb = build_augmented(da_train_indices, 60)
    domain_imdb = build_augmented(DA_train_indices, 0)
    episodic_data = episodic_imdb['data'].transpose(3, 2, 0, 1)
    episodic_set = {}
    for label, patch in zip(episodic_imdb['Labels'], episodic_data):
        episodic_set.setdefault(label, []).append(patch)
    target_loader = DataLoader(
        matcifar(domain_imdb, train=True, d=3, medicinal=0),
        batch_size=160, shuffle=True, num_workers=0, drop_last=True)
    print("LK patches loaded on demand; existing sampling and augmentation retained.")
    return support_loader, test_loader, episodic_set, target_loader, coordinates
