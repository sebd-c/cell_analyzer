# This module holds the helpers of the "native" crop mode of embed_crops and
# train_crop_classifier, where crops of different sizes and shapes (e.g. make_cell_crops
# --fit-cell) are given to the ViT without being resized to a square:
#   - every crop is zoomed by the SAME factor (--zoom), so proportions and relative
#     size between cells are kept, then zero padded (centered) to a multiple of the
#     patch size (x --bucket-step patches, so similar shapes share a bucket)
#   - crops with the same padded shape form a bucket; a batch only holds crops of
#     one bucket, so no resizing nor large padding is needed to stack them
#   - an attention mask removes tokens from the attention of every block:
#     'crop' masks only the padding, 'cell' also masks the patches with less than
#     --cell-threshold of cell pixels (the cls token is never masked)
#   - pooling weights are the fraction of cell pixels of each attended patch
##################################################################
# imports
import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F

#################################################################
# globals
ATTEND_MODES = ('crop', 'cell')


#################################################################
# crop preparation
def zoom_and_pad(image: np.ndarray,
                 mask: np.ndarray,
                 zoom: float,
                 patch_size: int,
                 bucket_step: int
                 ) -> tuple:
    """
    Zooms a crop (h, w, 3) and its cell mask (h, w) by zoom, then pads both (centered,
    with zeros) to a multiple of patch_size * bucket_step on each side.
    Returns (image, cell mask uint8, crop mask uint8: 1 where the zoomed crop is, 0 on padding)
    """
    height, width = mask.shape
    new_width, new_height = max(1, int(round(width * zoom))), max(1, int(round(height * zoom)))
    interpolation = cv.INTER_AREA if zoom < 1 else cv.INTER_LINEAR
    zoomed = cv.resize(image, (new_width, new_height), interpolation=interpolation)
    zoomed_mask = cv.resize(mask.astype(np.uint8), (new_width, new_height), interpolation=cv.INTER_NEAREST)
    if zoomed.ndim == 2:
        zoomed = zoomed[..., None]

    unit = patch_size * bucket_step
    padded_height = int(np.ceil(new_height / unit)) * unit
    padded_width = int(np.ceil(new_width / unit)) * unit
    top, left = (padded_height - new_height) // 2, (padded_width - new_width) // 2
    window = (slice(top, top + new_height), slice(left, left + new_width))

    padded = np.zeros((padded_height, padded_width, zoomed.shape[2]), dtype=zoomed.dtype)
    padded[window] = zoomed
    cell = np.zeros((padded_height, padded_width), dtype=np.uint8)
    cell[window] = zoomed_mask > 0
    crop = np.zeros((padded_height, padded_width), dtype=np.uint8)
    crop[window] = 1

    return padded, cell, crop


def group_by_shape(arrays: list) -> dict:
    """
    {(height, width): [positions in the list]} of a list of arrays
    """
    buckets = {}
    for position, array in enumerate(arrays):
        buckets.setdefault(array.shape[:2], []).append(position)

    return buckets


#################################################################
# patch masks
def get_patch_masks(cell: torch.Tensor,
                    crop: torch.Tensor,
                    patch_size: int,
                    attend: str,
                    cell_threshold: float
                    ) -> tuple:
    """
    From the (b, 1, H, W) cell and crop masks of a batch, returns
    the pooling weights of the patches (b, patches): fraction of cell pixels, 0 if not attended,
    and the attention mask of the tokens (b, 1 + patches) bool: cls first, always True.
    Patches follow the row major order of the ViT patch embedding
    """
    cell_fraction = F.avg_pool2d(cell.float(), patch_size).flatten(1)
    crop_fraction = F.avg_pool2d(crop.float(), patch_size).flatten(1)
    if attend == 'cell':
        attended = cell_fraction >= cell_threshold
        # a cell smaller than the threshold in every patch keeps its most covered patch
        attended[torch.arange(len(attended)), cell_fraction.argmax(1)] = True
    else:
        attended = crop_fraction > 0
    weights = cell_fraction * attended
    tokens = torch.cat([torch.ones((len(attended), 1), dtype=torch.bool, device=attended.device), attended], dim=1)

    return weights, tokens


def to_layer_mask(backbone_config,
                  hidden: torch.Tensor,
                  tokens: torch.Tensor):
    """
    Converts a (b, tokens) bool attention mask into the form the backbone's attention
    layers expect (depends on the attention implementation), for when the blocks are
    called one by one instead of through the model's forward
    """
    from transformers.masking_utils import create_bidirectional_mask

    return create_bidirectional_mask(config=backbone_config,
                                     inputs_embeds=hidden,
                                     attention_mask=tokens.long())


def masked_mean(patches: torch.Tensor,
                weights: torch.Tensor
                ) -> torch.Tensor:
    """
    Mean of the patch tokens (b, patches, dim) weighted by weights (b, patches)
    """
    return (patches * weights[..., None]).sum(1) / weights.sum(1, keepdim=True).clamp_min(1e-6)

######################################################################
# end of current module
