# This module trains a classifier directly on the cell crops (make_cell_crops output) to
# predict the sorting (FC) group from the pixels, one INPUT at a time:
#   - bf: brightfield rgb (phase contrast + x-gal), cyto: cytoplasm fluorescence (CFSE),
#     mask: the binary silhouette only (shape and size)
# so their information about the groups can be compared. Unlike the frozen embeddings of
# embed_crops, the network is fine-tuned: a DINOv2 backbone (last --unfreeze blocks
# trainable) with a linear head on [cls token, mask-weighted mean of the patch tokens].
# The frozen blocks are run once per crop and flip and cached (fp16, in memory), so only
# the trainable blocks run during training; the 4 flips are the augmentation.
# Crops keep their true scale (one window size for all cells), so size stays visible.
# Native mode (--zoom), for crops of different sizes (e.g. make_cell_crops --fit-cell):
# crops are zoomed by one factor for all cells and keep their shape instead of being
# resized to --image-size; crops of the same padded shape form a bucket, batches come
# from one bucket, an attention mask hides the padding (--attend crop) or the patches
# with too little cell (--attend cell) in every block, and small buckets are joined by
# gradient accumulation into steps of at least --batch-size cells (class weighted loss
# normalized over the whole step), see _native_crops
# Evaluation:
#   - 5 fold cross validation split by IMAGE (stratified by experiment x group), so no
#     image is in train and test; one model for all experiments, scored per experiment
#   - balanced accuracy of fc_group (4 classes) and of f and c (probabilities summed)
#   - image level accuracy: majority vote of the cells of each held-out image
#   - null: --n-null full cross validations with the labels shuffled BETWEEN images
#     (within experiment x dose), giving the accuracy reachable by memorising image
#     differences that are not the group
# Outputs: predictions_<input>.csv (out of fold probabilities per cell),
# results.csv, comparison.png (same layout as compare_inputs), train_log.csv, config.json
##################################################################
# imports
import copy
import json
import time
import cv2 as cv
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from os import makedirs
from os.path import join
from argparse import ArgumentParser
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from src._execution_formatting import enter_to_continue
from src._execution_formatting import print_execution_parameters
from src.models.clustering.embed_crops import DEFAULT_MODEL
from src.models.clustering.embed_crops import IMAGENET_MEAN
from src.models.clustering.embed_crops import IMAGENET_STD
from src.models.clustering.embed_crops import read_manifests
from src.models.clustering.embed_crops import read_crop
from src.models.clustering.embed_crops import scale_intensity
from src.models.clustering.embed_crops import get_global_scale
from src.models.clustering.analyze_fc_groups import DEFAULT_PATTERN
from src.models.clustering.analyze_fc_groups import add_groups
from src.models.clustering.compare_inputs import plot_comparison
from src.models.clustering._native_crops import ATTEND_MODES
from src.models.clustering._native_crops import zoom_and_pad
from src.models.clustering._native_crops import group_by_shape
from src.models.clustering._native_crops import get_patch_masks
from src.models.clustering._native_crops import to_layer_mask
from src.models.clustering._native_crops import masked_mean

#################################################################
# globals
RANDOM_STATE = 42
CHANNELS = ('bf', 'cyto', 'mask', 'bf_gray')


#################################################################
# data
def load_native_images(manifest: pd.DataFrame,
                       channel: str
                       ) -> tuple:
    """
    Native mode: all crops of a channel in their own shape, as lists of uint8 (h, w, 3)
    images and bool (h, w) masks
    """
    scale = get_global_scale(manifest, channel) if channel != 'mask' else 255.0
    images, masks = [], []
    for index, (_, row) in enumerate(manifest.iterrows()):
        image, mask = read_crop(row, channel)
        images.append((scale_intensity(image, mask, 'global', scale) * 255).astype(np.uint8))
        masks.append(mask)
        if index % 200 == 0:
            print(f'  loaded {index} of {len(manifest)} {channel} crops', flush=True)

    return images, masks


def load_images(manifest: pd.DataFrame,
                channel: str,
                image_size: int
                ) -> tuple:
    """
    All crops of a channel resized to image_size, as uint8 (n, s, s, 3) and masks (n, s, s)
    """
    # native mode has no fixed image size: crops are read in their own shape
    if image_size is None:
        return load_native_images(manifest, channel)

    scale = get_global_scale(manifest, channel) if channel != 'mask' else 255.0
    images = np.empty((len(manifest), image_size, image_size, 3), dtype=np.uint8)
    masks = np.empty((len(manifest), image_size, image_size), dtype=np.uint8)
    for index, (_, row) in enumerate(manifest.iterrows()):
        image, mask = read_crop(row, channel)
        image = scale_intensity(image, mask, 'global', scale)
        images[index] = (cv.resize(image, (image_size, image_size), interpolation=cv.INTER_AREA) * 255).astype(np.uint8)
        masks[index] = cv.resize(mask.astype(np.uint8), (image_size, image_size), interpolation=cv.INTER_NEAREST)
        if index % 200 == 0:
            print(f'  loaded {index} of {len(manifest)} {channel} crops', flush=True)

    return images, masks


def shuffle_between_images(df: pd.DataFrame,
                           rng: np.random.Generator
                           ) -> np.ndarray:
    """
    fc_group labels shuffled between the images of the same experiment x dose
    """
    images = df.drop_duplicates('image_name')[['image_name', 'experiment', 'dose', 'fc_group']].copy()
    for _, part in images.groupby(['experiment', 'dose']):
        images.loc[part.index, 'fc_group'] = rng.permutation(part['fc_group'].to_numpy())

    return df['image_name'].map(images.set_index('image_name')['fc_group']).to_numpy()


#################################################################
# model: the frozen part of the backbone runs once per crop and flip (cached), only the
# last --unfreeze blocks, the final layernorm and the head are trained
FLIPS = ((), (3,), (2,), (2, 3))


def load_backbone(model_name: str):
    """
    Pretrained DINOv2 (eval mode, on cpu)
    """
    from transformers import AutoModel

    return AutoModel.from_pretrained(model_name).eval()


@torch.no_grad()
def precompute_tokens(backbone,
                      images: np.ndarray,
                      masks: np.ndarray,
                      config: dict
                      ) -> tuple:
    """
    Hidden states after the frozen blocks for every crop and flip: (n, flips, tokens, dim)
    fp16 on cpu, and the mask weights of the patches (n, flips, patches)
    """
    # native mode: crops of different shapes are cached per bucket, see precompute_native_tokens
    if config.get('zoom'):
        return precompute_native_tokens(backbone, images, masks, config)

    device = config['device']
    layers = backbone.encoder.layer
    frozen = layers[:len(layers) - config['unfreeze']]
    backbone.to(device)
    patch_size = int(backbone.config.patch_size)
    grid = config['image_size'] // patch_size
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    tokens, weights = None, torch.empty((len(images), len(FLIPS), grid * grid), dtype=torch.float16)
    for start in range(0, len(images), config['batch_size']):
        rows = slice(start, start + config['batch_size'])
        pixels = (torch.from_numpy(images[rows]).to(device).permute(0, 3, 1, 2).float() / 255 - mean) / std
        mask = torch.from_numpy(masks[rows]).to(device)[:, None].float()
        for view, dims in enumerate(FLIPS):
            flipped = torch.flip(pixels, dims) if dims else pixels
            flipped_mask = torch.flip(mask, dims) if dims else mask
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == 'cuda'):
                hidden = backbone.embeddings(flipped)
                for layer in frozen:
                    hidden = layer(hidden)
            if tokens is None:
                tokens = torch.empty((len(images), len(FLIPS), hidden.shape[1], hidden.shape[2]), dtype=torch.float16)
            tokens[rows, view] = hidden.half().cpu()
            weights[rows, view] = F.adaptive_avg_pool2d(flipped_mask, grid).flatten(1).half().cpu()
        if start % (10 * config['batch_size']) == 0:
            print(f'  cached {start} of {len(images)} crops', flush=True)
    backbone.to('cpu')
    torch.cuda.empty_cache()

    return tokens, weights


@torch.no_grad()
def precompute_native_tokens(backbone,
                             images: list,
                             masks: list,
                             config: dict
                             ) -> tuple:
    """
    Native mode cache. Crops are zoomed and padded (_native_crops.zoom_and_pad), grouped by
    padded shape, and the frozen blocks run with the attention mask. Returns
    ({'buckets': [...]}, None), each bucket a dict with
    rows (n,): manifest rows of its crops, tokens (n, flips, 1 + patches, dim) fp16,
    weights (n, flips, patches) fp16 and attention (n, flips, 1 + patches) bool, on cpu
    """
    device = config['device']
    layers = backbone.encoder.layer
    frozen = layers[:len(layers) - config['unfreeze']]
    backbone.to(device)
    patch_size = int(backbone.config.patch_size)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    prepared = [zoom_and_pad(image, mask, config['zoom'], patch_size, config['bucket_step'])
                for image, mask in zip(images, masks)]

    buckets, done = [], 0
    for _, positions in sorted(group_by_shape([crop[0] for crop in prepared]).items()):
        positions = np.array(positions)
        bucket = {'rows': positions}
        for start in range(0, len(positions), config['batch_size']):
            chunk = positions[start:start + config['batch_size']]
            rows = slice(start, start + len(chunk))
            pixels = torch.from_numpy(np.stack([prepared[position][0] for position in chunk])).to(device)
            pixels = (pixels.permute(0, 3, 1, 2).float() / 255 - mean) / std
            cell = torch.from_numpy(np.stack([prepared[position][1] for position in chunk]))[:, None].to(device)
            crop = torch.from_numpy(np.stack([prepared[position][2] for position in chunk]))[:, None].to(device)
            for view, dims in enumerate(FLIPS):
                flipped = torch.flip(pixels, dims) if dims else pixels
                flipped_cell = torch.flip(cell, dims) if dims else cell
                flipped_crop = torch.flip(crop, dims) if dims else crop
                weights, attention = get_patch_masks(flipped_cell, flipped_crop, patch_size,
                                                     config['attend'], config['cell_threshold'])
                with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == 'cuda'):
                    hidden = backbone.embeddings(flipped)
                    layer_mask = to_layer_mask(backbone.config, hidden, attention)
                    for layer in frozen:
                        hidden = layer(hidden, layer_mask)
                if 'tokens' not in bucket:
                    bucket['tokens'] = torch.empty((len(positions), len(FLIPS), hidden.shape[1], hidden.shape[2]),
                                                   dtype=torch.float16)
                    bucket['weights'] = torch.empty((len(positions), len(FLIPS), weights.shape[1]), dtype=torch.float16)
                    bucket['attention'] = torch.empty((len(positions), len(FLIPS), attention.shape[1]), dtype=torch.bool)
                bucket['tokens'][rows, view] = hidden.half().cpu()
                bucket['weights'][rows, view] = weights.half().cpu()
                bucket['attention'][rows, view] = attention.cpu()
        buckets.append(bucket)
        done += len(positions)
        if len(buckets) % 20 == 0:
            print(f'  cached {done} of {len(images)} crops ({len(buckets)} shapes)', flush=True)
    backbone.to('cpu')
    torch.cuda.empty_cache()
    attended = np.mean([bucket['attention'][:, :, 1:].float().mean().item() for bucket in buckets])
    print(f'  {len(buckets)} crop shapes, mean fraction of attended patches per crop {attended:.2f}')

    return {'buckets': buckets}, None


class TrainableTop(nn.Module):
    """
    Last blocks of the backbone (fresh pretrained copy) + layernorm + linear head on
    [cls, mask-weighted mean of patch tokens]
    """
    def __init__(self, backbone, n_classes: int, unfreeze: int):
        super().__init__()
        layers = backbone.encoder.layer
        self.layers = copy.deepcopy(layers[len(layers) - unfreeze:])
        self.layernorm = copy.deepcopy(backbone.layernorm)
        hidden = backbone.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(2 * hidden, n_classes))

    def forward(self, hidden: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            hidden = layer(hidden)
        hidden = self.layernorm(hidden)
        patches = hidden[:, -weights.shape[1]:]
        pooled = (patches * weights[..., None]).sum(1) / weights.sum(1, keepdim=True).clamp_min(1e-6)

        return self.head(torch.cat([hidden[:, 0], pooled], dim=1))


class TrainableTopNative(TrainableTop):
    """
    TrainableTop for native mode: the attention mask is applied in every trainable block
    """
    def __init__(self, backbone, n_classes: int, unfreeze: int):
        super().__init__(backbone, n_classes, unfreeze)
        self.backbone_config = backbone.config

    def forward(self, hidden: torch.Tensor, weights: torch.Tensor, attention: torch.Tensor) -> torch.Tensor:
        layer_mask = to_layer_mask(self.backbone_config, hidden, attention)
        for layer in self.layers:
            hidden = layer(hidden, layer_mask)
        hidden = self.layernorm(hidden)
        pooled = masked_mean(hidden[:, -weights.shape[1]:], weights)

        return self.head(torch.cat([hidden[:, 0], pooled], dim=1))


def plan_native_steps(buckets: list,
                      in_train: np.ndarray,
                      batch_size: int,
                      rng: np.random.Generator
                      ) -> list:
    """
    One epoch of optimizer steps in native mode: the train cells of each bucket are shuffled
    and cut in chunks of at most batch_size (one bucket per chunk), then the shuffled chunks
    are joined until each step has at least batch_size cells (gradient accumulation).
    Returns a list of steps, each a list of (bucket index, positions inside the bucket)
    """
    chunks = []
    for bucket_index, bucket in enumerate(buckets):
        members = rng.permutation(np.flatnonzero(in_train[bucket['rows']]))
        chunks += [(bucket_index, members[start:start + batch_size]) for start in range(0, len(members), batch_size)]
    steps, current, count = [], [], 0
    for chunk_index in rng.permutation(len(chunks)):
        current.append(chunks[chunk_index])
        count += len(chunks[chunk_index][1])
        if count >= batch_size:
            steps.append(current)
            current, count = [], 0
    if current:
        steps.append(current)

    return steps


def train_fold_native(backbone,
                      cache: dict,
                      labels: np.ndarray,
                      train: np.ndarray,
                      test: np.ndarray,
                      config: dict,
                      seed: int
                      ) -> tuple:
    """
    train_fold for native mode: steps of one or more same-shape chunks (gradient accumulation),
    with the class weighted loss normalized by the class weights of the whole step, as in a
    single batch. Returns (test probabilities averaged over the flips, last epoch loss)
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = config['device']
    buckets = cache['buckets']
    n_classes = int(labels.max()) + 1
    model = TrainableTopNative(backbone, n_classes, config['unfreeze']).to(device)
    counts = np.bincount(labels[train], minlength=n_classes).clip(1)
    class_weights = torch.tensor(len(train) / (n_classes * counts), dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW([{'params': list(model.layers.parameters()) + list(model.layernorm.parameters()),
                                    'lr': config['lr_backbone']},
                                   {'params': model.head.parameters(), 'lr': config['lr_head']}],
                                  weight_decay=0.05)
    in_train = np.zeros(len(labels), dtype=bool)
    in_train[train] = True
    plans = [plan_native_steps(buckets, in_train, config['batch_size'], rng) for _ in range(config['epochs'])]
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=[config['lr_backbone'], config['lr_head']],
                                                    total_steps=sum(len(plan) for plan in plans), pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device == 'cuda')
    loss_value = np.nan
    model.train()
    for plan in plans:
        losses = []
        for step in plan:
            # sum of the class weights of the step: the loss is a weighted mean over all its chunks
            step_rows = np.concatenate([buckets[bucket_index]['rows'][members] for bucket_index, members in step])
            denominator = class_weights[torch.from_numpy(labels[step_rows]).to(device)].sum()
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for bucket_index, members in step:
                bucket = buckets[bucket_index]
                rows = torch.from_numpy(members)
                views = torch.from_numpy(rng.integers(0, len(FLIPS), len(members)))
                hidden = bucket['tokens'][rows, views].to(device).float()
                weight = bucket['weights'][rows, views].to(device).float()
                attention = bucket['attention'][rows, views].to(device)
                target = torch.from_numpy(labels[bucket['rows'][members]]).to(device)
                with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == 'cuda'):
                    loss = F.cross_entropy(model(hidden, weight, attention), target,
                                           weight=class_weights, reduction='sum') / denominator
                scaler.scale(loss).backward()
                step_loss += loss.item()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(step_loss)
        loss_value = float(np.mean(losses))

    model.eval()
    probabilities = np.zeros((len(test), n_classes))
    in_test = np.zeros(len(labels), dtype=bool)
    in_test[test] = True
    test_position = np.full(len(labels), -1)
    test_position[test] = np.arange(len(test))
    with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.float16, enabled=device == 'cuda'):
        for bucket in buckets:
            members = np.flatnonzero(in_test[bucket['rows']])
            for start in range(0, len(members), config['batch_size']):
                chunk = members[start:start + config['batch_size']]
                rows = torch.from_numpy(chunk)
                views = [model(bucket['tokens'][rows, view].to(device).float(),
                               bucket['weights'][rows, view].to(device).float(),
                               bucket['attention'][rows, view].to(device)).float().softmax(1)
                         for view in range(len(FLIPS))]
                probabilities[test_position[bucket['rows'][chunk]]] = torch.stack(views).mean(0).cpu().numpy()
    del model, optimizer
    torch.cuda.empty_cache()

    return probabilities, loss_value


def train_fold(backbone,
               tokens: torch.Tensor,
               weights: torch.Tensor,
               labels: np.ndarray,
               train: np.ndarray,
               test: np.ndarray,
               config: dict,
               seed: int
               ) -> tuple:
    """
    Trains the top on the train cells (a random flip per cell and step as augmentation),
    returns (test probabilities averaged over the flips, last epoch loss)
    """
    # native mode: tokens is the bucket cache of precompute_native_tokens
    if isinstance(tokens, dict):
        return train_fold_native(backbone, tokens, labels, train, test, config, seed)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = config['device']
    n_classes = int(labels.max()) + 1
    model = TrainableTop(backbone, n_classes, config['unfreeze']).to(device)
    counts = np.bincount(labels[train], minlength=n_classes).clip(1)
    class_weights = torch.tensor(len(train) / (n_classes * counts), dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW([{'params': list(model.layers.parameters()) + list(model.layernorm.parameters()),
                                    'lr': config['lr_backbone']},
                                   {'params': model.head.parameters(), 'lr': config['lr_head']}],
                                  weight_decay=0.05)
    n_steps = config['epochs'] * int(np.ceil(len(train) / config['batch_size']))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=[config['lr_backbone'], config['lr_head']],
                                                    total_steps=n_steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device == 'cuda')
    loss_value = np.nan
    model.train()
    for _ in range(config['epochs']):
        order = rng.permutation(train)
        losses = []
        for start in range(0, len(order), config['batch_size']):
            rows = torch.from_numpy(order[start:start + config['batch_size']])
            views = torch.from_numpy(rng.integers(0, len(FLIPS), len(rows)))
            hidden = tokens[rows, views].to(device).float()
            weight = weights[rows, views].to(device).float()
            target = torch.from_numpy(labels[rows.numpy()]).to(device)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == 'cuda'):
                loss = F.cross_entropy(model(hidden, weight), target, weight=class_weights)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.item())
        loss_value = float(np.mean(losses))

    model.eval()
    probabilities = []
    with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.float16, enabled=device == 'cuda'):
        for start in range(0, len(test), config['batch_size']):
            rows = torch.from_numpy(test[start:start + config['batch_size']])
            views = [model(tokens[rows, view].to(device).float(), weights[rows, view].to(device).float())
                     .float().softmax(1) for view in range(len(FLIPS))]
            probabilities.append(torch.stack(views).mean(0).cpu().numpy())
    del model, optimizer
    torch.cuda.empty_cache()

    return np.concatenate(probabilities), loss_value


def cross_validate(backbone,
                   tokens: torch.Tensor,
                   weights: torch.Tensor,
                   df: pd.DataFrame,
                   labels: np.ndarray,
                   config: dict,
                   seed: int,
                   log_rows: list,
                   run_name: str
                   ) -> np.ndarray:
    """
    Out of fold probabilities, folds split by image and stratified by experiment x label
    """
    probabilities = np.zeros((len(df), int(labels.max()) + 1))
    strata = df['experiment'].to_numpy() + '_' + labels.astype(str)
    folds = StratifiedGroupKFold(n_splits=config['n_splits'], shuffle=True, random_state=seed)
    for fold, (train, test) in enumerate(folds.split(np.zeros(len(df)), strata, df['image_name'])):
        start = time.time()
        probabilities[test], loss = train_fold(backbone, tokens, weights, labels, train, test, config, seed + fold)
        accuracy = np.mean(probabilities[test].argmax(1) == labels[test])
        log_rows.append({'run': run_name, 'fold': fold, 'n_train': len(train), 'n_test': len(test),
                         'train_loss': loss, 'test_accuracy': accuracy, 'seconds': time.time() - start})
        print(f'  {run_name} fold {fold + 1}/{config["n_splits"]}: loss {loss:.3f}, '
              f'test acc {accuracy:.2f} ({time.time() - start:.0f}s)', flush=True)

    return probabilities


#################################################################
# scoring
def score(df: pd.DataFrame,
          probabilities: np.ndarray,
          labels: np.ndarray,
          classes: np.ndarray
          ) -> list:
    """
    Per experiment: balanced accuracy of fc_group, f and c (summed probabilities) on cells,
    and image level accuracy of fc_group (majority vote)
    """
    rows = []
    f_plus = np.array([name.startswith('f+') for name in classes])
    c_plus = np.array(['c+' in name for name in classes])
    for experiment in sorted(df['experiment'].unique()):
        cells = (df['experiment'] == experiment).to_numpy()
        part = probabilities[cells]
        truth = classes[labels[cells]]
        predicted = classes[part.argmax(1)]
        result = {'experiment': experiment,
                  'fc_group': balanced_accuracy_score(truth, predicted),
                  'f': balanced_accuracy_score([name.startswith('f+') for name in truth],
                                               part[:, f_plus].sum(1) > 0.5),
                  'c': balanced_accuracy_score(['c+' in name for name in truth],
                                               part[:, c_plus].sum(1) > 0.5)}
        votes = pd.DataFrame({'image': df.loc[cells, 'image_name'].to_numpy(), 'truth': truth, 'predicted': predicted})
        per_image = votes.groupby('image').agg(truth=('truth', 'first'),
                                               predicted=('predicted', lambda values: values.mode().iloc[0]))
        result['image_accuracy'] = balanced_accuracy_score(per_image['truth'], per_image['predicted'])
        rows.append(result)

    return rows


#################################################################
# main pipeline
def train_crop_classifier(crop_folders: list,
                          channels: list,
                          pattern: str,
                          config: dict,
                          n_null: int,
                          output_folder: str
                          ) -> None:
    """
    Cross validated crop classifier for each input channel, with the shuffled-images null
    """
    makedirs(output_folder, exist_ok=True)
    manifest = add_groups(read_manifests(crop_folders), pattern).reset_index(drop=True)
    classes, labels = np.unique(manifest['fc_group'].to_numpy(), return_inverse=True)
    config['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'{len(manifest)} crops, {manifest["image_name"].nunique()} images, classes {list(classes)}, '
          f'device {config["device"]}')
    with open(join(output_folder, 'config.json'), 'w') as file:
        json.dump({**config, 'channels': channels, 'n_null': n_null, 'crop_folders': crop_folders}, file, indent=2)

    backbone = load_backbone(config['model_name'])
    rng = np.random.default_rng(RANDOM_STATE)
    null_labels = [np.searchsorted(classes, shuffle_between_images(manifest, rng)) for _ in range(n_null)]
    score_rows, log_rows = [], []
    for channel in channels:
        print(f'\n#### {channel}')
        images, masks = load_images(manifest, channel, config['image_size'])
        tokens, weights = precompute_tokens(backbone, images, masks, config)
        del images, masks
        probabilities = cross_validate(backbone, tokens, weights, manifest, labels, config, RANDOM_STATE,
                                       log_rows, f'{channel}')
        predictions = manifest[['cell_id', 'experiment', 'image_name', 'fc_group', 'dose']].copy()
        for index, name in enumerate(classes):
            predictions[f'p_{name}'] = probabilities[:, index]
        predictions['predicted'] = classes[probabilities.argmax(1)]
        predictions.to_csv(join(output_folder, f'predictions_{channel}.csv'), index=False)
        score_rows += [{'input': channel, 'run': 'real', **row} for row in score(manifest, probabilities, labels, classes)]

        for null_index, shuffled in enumerate(null_labels):
            null_probabilities = cross_validate(backbone, tokens, weights, manifest, shuffled, config,
                                                RANDOM_STATE + 1000 * (null_index + 1), log_rows,
                                                f'{channel} null {null_index + 1}')
            score_rows += [{'input': channel, 'run': f'null_{null_index + 1}', **row}
                           for row in score(manifest, null_probabilities, shuffled, classes)]
        pd.DataFrame(score_rows).to_csv(join(output_folder, 'scores_all_runs.csv'), index=False)
        pd.DataFrame(log_rows).to_csv(join(output_folder, 'train_log.csv'), index=False)
        del tokens, weights

    scores = pd.DataFrame(score_rows)
    results = []
    for (channel, experiment), part in scores.groupby(['input', 'experiment']):
        real = part[part['run'] == 'real'].iloc[0]
        null = part[part['run'] != 'real']
        for target, chance in (('fc_group', 1 / len(classes)), ('f', 0.5), ('c', 0.5), ('image_accuracy', 1 / len(classes))):
            values = null[target].to_numpy()
            results.append({'input': channel, 'experiment': experiment, 'target': target,
                            'balanced_accuracy': real[target], 'chance': chance,
                            'null_mean': values.mean() if len(values) else np.nan,
                            'null_95': values.max() if len(values) else np.nan,
                            'p_value': (1 + np.sum(values >= real[target])) / (1 + len(values)) if len(values) else np.nan})
    results = pd.DataFrame(results)
    results.to_csv(join(output_folder, 'results.csv'), index=False)
    plot_comparison(results[results['target'] != 'image_accuracy'].rename(columns={'input': 'features'}),
                    join(output_folder, 'comparison.png'))
    print('\n' + results.pivot_table(index=['target', 'experiment'], columns='input',
                                     values='balanced_accuracy').to_string(float_format='%.2f'))
    print('(null_95 column of results.csv is the best null run: with few null runs the p-value '
          'can be at best 1 / (n_null + 1))')
    print(f'\noutput saved to {output_folder}')
    print('analysis complete!')


######################################################################
# argument parsing related functions
def get_args_dict() -> dict:
    """
    Parses the arguments and returns a dictionary of the arguments.
    """
    description = 'fine-tunes a crop classifier of the fc groups on each input channel and compares them'
    parser = ArgumentParser(description=description)
    parser.add_argument('-i', '--crop-folders', dest='crop_folders', nargs='+', required=True,
                        help='folders with crops_manifest.csv (make_cell_crops output)')
    parser.add_argument('-c', '--channels', dest='channels', nargs='+', default=['bf', 'cyto', 'mask'],
                        choices=CHANNELS, help='inputs to compare, each trained separately')
    parser.add_argument('-p', '--pattern', dest='pattern', default=DEFAULT_PATTERN,
                        help='regex with named groups f, c and dose, applied to the image name')
    parser.add_argument('--model', dest='model_name', default=DEFAULT_MODEL, help='hugging face backbone')
    parser.add_argument('--image-size', dest='image_size', type=int, default=448,
                        help='input size (crops keep their true scale, multiple of 14)')
    parser.add_argument('--unfreeze', dest='unfreeze', type=int, default=2, help='trainable last blocks')
    parser.add_argument('--epochs', dest='epochs', type=int, default=8)
    parser.add_argument('-b', '--batch-size', dest='batch_size', type=int, default=16)
    parser.add_argument('--lr-backbone', dest='lr_backbone', type=float, default=2e-5)
    parser.add_argument('--lr-head', dest='lr_head', type=float, default=1e-3)
    parser.add_argument('--n-splits', dest='n_splits', type=int, default=5)
    parser.add_argument('--n-null', dest='n_null', type=int, default=2,
                        help='cross validations with labels shuffled between images (each as long as the real one)')
    parser.add_argument('--zoom', dest='zoom', type=float, default=None,
                        help='native mode: zooms every crop by this same factor (e.g. 3) and keeps its shape '
                             'instead of resizing it to --image-size (for crops of different sizes)')
    parser.add_argument('--attend', dest='attend', default='crop', choices=ATTEND_MODES,
                        help='native mode: tokens seen by the attention, the whole crop (only padding '
                             'masked) or only the patches of the cell')
    parser.add_argument('--cell-threshold', dest='cell_threshold', type=float, default=0.5,
                        help='native mode, --attend cell: min fraction of cell pixels for a patch to be attended')
    parser.add_argument('--bucket-step', dest='bucket_step', type=int, default=1,
                        help='native mode: crops are padded to a multiple of this many patches, so more '
                             'crops share a shape (more padding, masked)')
    parser.add_argument('-o', '--output-folder', dest='output_folder', required=True,
                        help='folder which will contain the results')
    args_dict = vars(parser.parse_args())

    return args_dict


######################################################################
# defining main function
def main():
    """Runs main code."""
    args_dict = get_args_dict()
    print_execution_parameters(params_dict=args_dict)
    enter_to_continue()
    config = {key: args_dict[key] for key in ('model_name', 'image_size', 'unfreeze', 'epochs', 'batch_size',
                                              'lr_backbone', 'lr_head', 'n_splits')}
    config.update({key: args_dict[key] for key in ('zoom', 'attend', 'cell_threshold', 'bucket_step')})
    # native mode has no fixed image size (crops keep their shape)
    if config['zoom']:
        config['image_size'] = None
    train_crop_classifier(crop_folders=args_dict['crop_folders'],
                          channels=args_dict['channels'],
                          pattern=args_dict['pattern'],
                          config=config,
                          n_null=args_dict['n_null'],
                          output_folder=args_dict['output_folder'])


######################################################################
# running main function
if __name__ == '__main__':
    main()

######################################################################
# end of current module
