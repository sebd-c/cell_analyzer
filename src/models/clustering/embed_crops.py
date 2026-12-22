# This module turns cell crops (output of make_cell_crops) into feature vectors learned
# by a self-supervised vision model (DINOv2, never trained on labels, so the features are
# not limited to what a human decided to measure), for image based clustering.
# Per crop:
#   - channel: cyto (grayscale fluorescence), bf (rgb brightfield, CONTAINS the x-gal
#     color), bf_gray (brightfield as luminance, x-gal color mostly removed) or mask (the
#     binary silhouette only: shape and size, no intensity or texture)
#   - intensity: global (divided by one percentile of all in-mask pixels, so relative
#     brightness between cells is kept), per_crop (each crop stretched, brightness lost)
#     or none
#   - resized to --image-size, normalized as the model expects
#   - embedding: cls token, mean of the patch tokens inside the cell mask, or both
#   - test time augmentation (--tta): mean over the 4 flips, so the polarity of the
#     (aligned) cell doesn't matter
#   - native mode (--zoom): instead of resizing to --image-size, every crop is zoomed by
#     the same factor and padded to the patch grid, keeping its shape and relative size
#     (for crops of different sizes, e.g. make_cell_crops --fit-cell); crops of the same
#     padded shape are batched together and an attention mask hides the padding
#     (--attend crop) or every patch with too little cell (--attend cell), see _native_crops
# Output folder layout is the same as prepare_features (prepared_features.pickle with
# metadata + emb_XXX columns, selected_features.csv), so run_density_graph, stability,
# null_models and the interpretation modules can be run on it unchanged.
# The un-normalized embeddings and the settings are also saved (raw_embeddings.npy,
# embed_config.json), as the image interpretation module needs them
# Requires transformers (pip install transformers); model weights are downloaded once
# from the hugging face hub
##################################################################
# imports
import json
import cv2 as cv
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from os import makedirs
from os.path import join
from argparse import ArgumentParser
from src._execution_formatting import enter_to_continue
from src._execution_formatting import print_progress_message
from src._execution_formatting import print_execution_parameters
from src.models.clustering._native_crops import ATTEND_MODES
from src.models.clustering._native_crops import zoom_and_pad
from src.models.clustering._native_crops import group_by_shape
from src.models.clustering._native_crops import get_patch_masks
from src.models.clustering._native_crops import masked_mean

#################################################################
# globals
DEFAULT_MODEL = 'facebook/dinov2-small'
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
GLOBAL_PERCENTILE = 99.5
RANDOM_STATE = 42


#################################################################
# loading
def read_manifests(crop_folders: list) -> pd.DataFrame:
    """
    Concatenates the crops manifests of the given folders
    """
    manifests = [pd.read_csv(join(folder, 'crops_manifest.csv')) for folder in crop_folders]
    for manifest, folder in zip(manifests, crop_folders):
        manifest['crop_folder'] = folder

    return pd.concat(manifests, ignore_index=True)


def read_crop(row: pd.Series,
              channel: str
              ) -> tuple:
    """
    Reads a crop as float rgb (h, w, 3) in its original range, and its mask (h, w) bool
    """
    folder = 'cyto' if channel == 'cyto' else 'bf'
    image = cv.imread(join(row['crop_folder'], folder, row['crop_name']), -1)
    mask = cv.imread(join(row['crop_folder'], 'mask', row['crop_name']), 0) > 0
    if channel == 'mask':
        image = np.repeat((mask * 255.0)[..., None], 3, axis=2)
    elif channel == 'cyto':
        image = np.repeat(image[..., None], 3, axis=2)
    elif channel == 'bf':
        image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
    else:
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        image = np.repeat(gray[..., None], 3, axis=2)

    return image.astype(np.float32), mask


def get_global_scale(manifest: pd.DataFrame,
                     channel: str,
                     n_sample: int = 500
                     ) -> float:
    """
    GLOBAL_PERCENTILE of in-mask pixel values over a sample of crops
    """
    rng = np.random.default_rng(RANDOM_STATE)
    rows = rng.choice(len(manifest), min(n_sample, len(manifest)), replace=False)
    values = []
    for row_index in rows:
        image, mask = read_crop(manifest.iloc[row_index], channel)
        values.append(image[mask].ravel())

    return float(np.percentile(np.concatenate(values), GLOBAL_PERCENTILE)) or 1.0


def scale_intensity(image: np.ndarray,
                    mask: np.ndarray,
                    mode: str,
                    global_scale: float
                    ) -> np.ndarray:
    """
    Brings the crop to [0, 1] according to the intensity mode
    """
    if mode == 'global':
        image = image / global_scale
    elif mode == 'per_crop':
        inside = image[mask]
        low, high = (np.percentile(inside, [0.5, 99.5]) if inside.size else (0, 1))
        image = (image - low) / max(high - low, 1e-6)
        image[~mask] = 0
    else:
        image = image / 255.0

    return np.clip(image, 0, 1)


#################################################################
# model
def load_model(model_name: str,
               device: str
               ):
    """
    Loads a DINOv2 (or other ViT) backbone from the hugging face hub
    """
    try:
        from transformers import AutoModel
    except ImportError as error:
        raise ImportError('embed_crops needs transformers: pip install transformers') from error

    model = AutoModel.from_pretrained(model_name)

    return model.to(device).eval()


def to_tensor(images: list,
              image_size: int,
              device: str
              ) -> torch.Tensor:
    """
    Stacks [0, 1] rgb crops into a normalized (b, 3, s, s) tensor
    """
    batch = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).to(device)
    batch = F.interpolate(batch, size=(image_size, image_size), mode='bilinear', antialias=True,
                          align_corners=False)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    return (batch - mean) / std


@torch.no_grad()
def embed_tensor(model,
                 batch: torch.Tensor,
                 weights: torch.Tensor,
                 pooling: str
                 ) -> torch.Tensor:
    """
    Embedding of a normalized batch: cls token, masked mean of patch tokens, or both
    """
    tokens = model(pixel_values=batch).last_hidden_state
    n_patches = weights.shape[1]
    cls = tokens[:, 0]
    patches = tokens[:, -n_patches:]
    masked_mean = (patches * weights[..., None]).sum(1) / weights.sum(1, keepdim=True).clamp_min(1e-6)
    if pooling == 'cls':
        return cls
    if pooling == 'mask_mean':
        return masked_mean

    return torch.cat([cls, masked_mean], dim=1)


@torch.no_grad()
def embed_images_native(model,
                        images: list,
                        masks: list,
                        config: dict,
                        device: str
                        ) -> np.ndarray:
    """
    Native mode embeddings of a list of [0, 1] crops of any size: each crop is zoomed by
    config['zoom'] and padded to the patch grid, crops of the same padded shape run
    together with the attention mask, and flips are averaged if config['tta'].
    Returns the embeddings in the order of the input list
    """
    patch_size = config['patch_size']
    prepared = [zoom_and_pad(image.astype(np.float32), mask, config['zoom'], patch_size, config['bucket_step'])
                for image, mask in zip(images, masks)]
    flips = [(), (3,), (2,), (2, 3)] if config['tta'] else [()]
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    output = [None] * len(images)
    for positions in group_by_shape([crop[0] for crop in prepared]).values():
        batch = torch.from_numpy(np.stack([prepared[position][0] for position in positions])).permute(0, 3, 1, 2)
        batch = (batch.to(device) - mean) / std
        cell = torch.from_numpy(np.stack([prepared[position][1] for position in positions]))[:, None].to(device)
        crop = torch.from_numpy(np.stack([prepared[position][2] for position in positions]))[:, None].to(device)

        embeddings = []
        for dims in flips:
            flipped = torch.flip(batch, dims) if dims else batch
            flipped_cell = torch.flip(cell, dims) if dims else cell
            flipped_crop = torch.flip(crop, dims) if dims else crop
            weights, tokens = get_patch_masks(flipped_cell, flipped_crop, patch_size,
                                              config['attend'], config['cell_threshold'])
            hidden = model(pixel_values=flipped, attention_mask=tokens.long()).last_hidden_state
            cls = hidden[:, 0]
            pooled = masked_mean(hidden[:, -weights.shape[1]:], weights)
            embeddings.append(cls if config['pooling'] == 'cls'
                              else pooled if config['pooling'] == 'mask_mean'
                              else torch.cat([cls, pooled], dim=1))
        averaged = torch.stack(embeddings).mean(0).float().cpu().numpy()
        for row, position in enumerate(positions):
            output[position] = averaged[row]

    return np.stack(output)


def embed_images(model,
                 images: list,
                 masks: list,
                 config: dict,
                 device: str
                 ) -> np.ndarray:
    """
    Embeddings of a list of [0, 1] crops, averaged over flips if config['tta']
    """
    # native mode: crops keep their shape (one zoom for all cells), see embed_images_native
    if config.get('zoom'):
        return embed_images_native(model, images, masks, config, device)

    grid = config['image_size'] // config['patch_size']
    flips = [(), (3,), (2,), (2, 3)] if config['tta'] else [()]
    batch = to_tensor(images, config['image_size'], device)
    weights_image = torch.from_numpy(np.stack(masks).astype(np.float32))[:, None].to(device)

    embeddings = []
    for dims in flips:
        flipped = torch.flip(batch, dims) if dims else batch
        flipped_masks = torch.flip(weights_image, dims) if dims else weights_image
        weights = F.adaptive_avg_pool2d(flipped_masks, grid).flatten(1)
        embeddings.append(embed_tensor(model, flipped, weights, config['pooling']))

    return torch.stack(embeddings).mean(0).float().cpu().numpy()


def load_crops(rows: pd.DataFrame,
               config: dict
               ) -> tuple:
    """
    Reads and intensity-scales the crops of some manifest rows
    """
    images, masks = [], []
    for _, row in rows.iterrows():
        image, mask = read_crop(row, config['channel'])
        images.append(scale_intensity(image, mask, config['intensity'], config['global_scale']))
        masks.append(mask)

    return images, masks


#################################################################
# main pipeline
def embed_crops(crop_folders: list,
                channel: str,
                intensity: str,
                pooling: str,
                tta: bool,
                model_name: str,
                image_size: int,
                batch_size: int,
                norm_by: str,
                zoom: float | None,
                attend: str,
                cell_threshold: float,
                bucket_step: int,
                output_folder: str
                ) -> None:
    """
    Embeds every crop and saves the embeddings in the prepare_features layout
    """
    makedirs(output_folder, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    manifest = read_manifests(crop_folders)
    print(f'{len(manifest)} crops, device {device}')

    model = load_model(model_name, device)
    config = {'model_name': model_name,
              'channel': channel,
              'intensity': intensity,
              'pooling': pooling,
              'tta': tta,
              'image_size': image_size,
              'patch_size': int(getattr(model.config, 'patch_size', 14)),
              'global_scale': get_global_scale(manifest, channel) if intensity == 'global' else 1.0,
              'zoom': zoom,
              'attend': attend,
              'cell_threshold': cell_threshold,
              'bucket_step': bucket_step,
              'crop_folders': crop_folders}
    if zoom:
        print(f'native mode: crops zoomed x{zoom} and kept in their shape (--image-size not used), '
              f'attention on the {attend}')

    chunks = []
    n_batches = int(np.ceil(len(manifest) / batch_size))
    for batch_index in range(n_batches):
        print_progress_message(base_string='embedding batch #INDEX# of #TOTAL#',
                               index=batch_index + 1,
                               total=n_batches)
        rows = manifest.iloc[batch_index * batch_size:(batch_index + 1) * batch_size]
        images, masks = load_crops(rows, config)
        chunks.append(embed_images(model, images, masks, config, device))
    raw = np.concatenate(chunks)

    # l2 normalization, then z-score inside each group (or globally)
    normalized = raw / np.linalg.norm(raw, axis=1, keepdims=True).clip(1e-12)
    groups = [np.arange(len(manifest))] if norm_by == 'none' \
        else [np.flatnonzero(manifest[norm_by].to_numpy() == group) for group in manifest[norm_by].unique()]
    for rows in groups:
        normalized[rows] = (normalized[rows] - normalized[rows].mean(0)) / normalized[rows].std(0).clip(1e-6)

    columns = [f'emb_{index:03d}' for index in range(raw.shape[1])]
    prepared = pd.concat([manifest.reset_index(drop=True),
                          pd.DataFrame(normalized, columns=columns)], axis=1)
    prepared.to_pickle(join(output_folder, 'prepared_features.pickle'))
    pd.DataFrame({'feature': columns}).to_csv(join(output_folder, 'selected_features.csv'), index=False)
    np.save(join(output_folder, 'raw_embeddings.npy'), raw)
    manifest.to_csv(join(output_folder, 'embedded_crops.csv'), index=False)
    with open(join(output_folder, 'embed_config.json'), 'w') as config_file:
        json.dump(config, config_file, indent=2)

    print(f'\n{raw.shape[0]} crops embedded in {raw.shape[1]} dimensions')
    print(f'output saved to {output_folder}')
    print('analysis complete!')


######################################################################
# argument parsing related functions
def get_args_dict() -> dict:
    """
    Parses the arguments and returns a dictionary of the arguments.
    """
    description = 'embeds cell crops with a self-supervised vision model (DINOv2) for image based clustering'
    parser = ArgumentParser(description=description)
    parser.add_argument('-i', '--crop-folders',
                        dest='crop_folders',
                        required=True,
                        nargs='+',
                        help='output folders of make_cell_crops (with crops_manifest.csv)')
    parser.add_argument('-c', '--channel',
                        dest='channel',
                        default='cyto',
                        choices=['cyto', 'bf', 'bf_gray', 'mask'],
                        help='crop channel to embed (bf contains the x-gal color)')
    parser.add_argument('--intensity',
                        dest='intensity',
                        default='global',
                        choices=['global', 'per_crop', 'none'],
                        help='intensity scaling (global keeps relative brightness between cells)')
    parser.add_argument('--pooling',
                        dest='pooling',
                        default='both',
                        choices=['cls', 'mask_mean', 'both'],
                        help='token pooling of the embedding')
    parser.add_argument('--no-tta',
                        dest='no_tta',
                        action='store_true',
                        help='skips averaging over flips')
    parser.add_argument('-m', '--model',
                        dest='model',
                        default=DEFAULT_MODEL,
                        help='hugging face model name')
    parser.add_argument('--image-size',
                        dest='image_size',
                        type=int,
                        default=224,
                        help='input size of the model (multiple of the patch size, 14 for dinov2)')
    parser.add_argument('-b', '--batch-size',
                        dest='batch_size',
                        type=int,
                        default=32,
                        help='crops per batch')
    parser.add_argument('--norm-by',
                        dest='norm_by',
                        default='experiment',
                        choices=['experiment', 'image_name', 'none'],
                        help='group inside which embeddings are z-scored')
    parser.add_argument('--zoom',
                        dest='zoom',
                        type=float,
                        default=None,
                        help='native mode: zooms every crop by this same factor (e.g. 3) and keeps its shape '
                             'instead of resizing it to --image-size (for crops of different sizes)')
    parser.add_argument('--attend',
                        dest='attend',
                        default='crop',
                        choices=ATTEND_MODES,
                        help='native mode: tokens seen by the attention, the whole crop (only padding '
                             'masked) or only the patches of the cell')
    parser.add_argument('--cell-threshold',
                        dest='cell_threshold',
                        type=float,
                        default=0.5,
                        help='native mode, --attend cell: min fraction of cell pixels for a patch to be attended')
    parser.add_argument('--bucket-step',
                        dest='bucket_step',
                        type=int,
                        default=1,
                        help='native mode: crops are padded to a multiple of this many patches, so more '
                             'crops share a shape and are batched together (more padding, masked)')
    parser.add_argument('-o', '--output-folder',
                        dest='output_folder',
                        required=True,
                        help='folder which will contain the embeddings')
    args_dict = vars(parser.parse_args())

    return args_dict


######################################################################
# defining main function
def main():
    """Runs main code."""
    args_dict = get_args_dict()
    print_execution_parameters(params_dict=args_dict)
    enter_to_continue()
    embed_crops(crop_folders=args_dict['crop_folders'],
                channel=args_dict['channel'],
                intensity=args_dict['intensity'],
                pooling=args_dict['pooling'],
                tta=not args_dict['no_tta'],
                model_name=args_dict['model'],
                image_size=args_dict['image_size'],
                batch_size=args_dict['batch_size'],
                norm_by=args_dict['norm_by'],
                zoom=args_dict['zoom'],
                attend=args_dict['attend'],
                cell_threshold=args_dict['cell_threshold'],
                bucket_step=args_dict['bucket_step'],
                output_folder=args_dict['output_folder'])


######################################################################
# running main function
if __name__ == '__main__':
    main()

######################################################################
# end of current module
