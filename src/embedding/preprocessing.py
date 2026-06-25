import torch.nn.functional as F
import torch
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
import numpy as np


_IMAGENET_STATS_CACHE: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

def hu_window(image):
    """
    Apply Hounsfield Unit (HU) windowing to a CT image to scale values selecting
    the range of values of the human body, which is between -1000 and 2500 HU.

    Input: Tensor [B, C, H, W] with HU values

    Output: Tensor [B, C, H, W] with HU values scaled to [0, 1]
    """

    # Define standard lung window parameters
    window_min = -1000  # HU value of air
    window_max = 2500   # HU value for the densest bone tissues with some margin
    
    # Apply clipping and scaling
    image = torch.clamp(image, window_min, window_max)
    image = (image - window_min) / (window_max - window_min)
    
    return image

def scale_images(image, image_size, HU=False, interpolation="bilinear"):

    # Reshape input to image_size
    if image.shape[-2:] != (image_size, image_size):
        kwargs = {}
        if interpolation in {"bilinear", "bicubic"}:
            kwargs["align_corners"] = False
        image = F.interpolate(image, size=(image_size, image_size), mode=interpolation, **kwargs)

    # Apply HU windowing if specified
    if HU:
        image = hu_window(image)

    # Normalize with imagenet parameters (as per implementation, https://github.com/facebookresearch/hiera/blob/main/examples/inference.ipynb)
    # In RGB!!!
    cache_key = (image.device, image.dtype)
    mean, std = _IMAGENET_STATS_CACHE.get(cache_key, (None, None))
    if mean is None or std is None:
        mean = image.new_tensor(IMAGENET_DEFAULT_MEAN).view(1, 3, 1, 1)
        std = image.new_tensor(IMAGENET_DEFAULT_STD).view(1, 3, 1, 1)
        _IMAGENET_STATS_CACHE[cache_key] = (mean, std)
    image = (image - mean) / std
    return image

def _volume_scale_params(
    vol: np.ndarray,
    method: str = "percentile",   # "minmax" or "percentile"
    p_low: float = 1.0,
    p_high: float = 99.0,
):
    """
    Returns (vmin, vmax) for consistent scaling across slices.
    percentile method is more robust to outliers.
    """
    v = vol.astype(np.float32)

    if method == "minmax":
        vmin = float(np.nanmin(v))
        vmax = float(np.nanmax(v))
    elif method == "percentile":
        vmin = float(np.nanpercentile(v, p_low))
        vmax = float(np.nanpercentile(v, p_high))
    else:
        raise ValueError("method must be 'minmax' or 'percentile'")

    # avoid degenerate
    if not np.isfinite(vmin): vmin = 0.0
    if not np.isfinite(vmax): vmax = vmin + 1.0
    if (vmax - vmin) < 1e-8:
        vmax = vmin + 1.0

    return vmin, vmax

def _scale_slice(sl: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    # Scale a 2D slice using fixed (vmin, vmax) from the whole volume.
    if sl.ndim == 3 and sl.shape[-1] == 1:
        sl = sl[..., 0]
    if sl.ndim != 2:
        raise ValueError(f"Expected 2D slice after squeezing, got shape {sl.shape}")
    
    sl_f = sl.astype(np.float32)
    out = (sl_f - vmin) / (vmax - vmin)
    out = np.clip(out, 0.0, 1.0).astype(np.float32)
    return out


def _normalize_volume_layout(vol: np.ndarray) -> np.ndarray:
    """
    Returns volume in (D,H,W).
    Accepts common layouts:
      - (D,H,W)
      - (D,H,W,1)
      - (1,D,H,W) or (C,D,H,W) where C in {1,3,4} -> takes channel 0
    """
    vol = np.asarray(vol)

    if vol.ndim == 3:
        return vol

    if vol.ndim == 4:
        # (D,H,W,1)
        if vol.shape[-1] == 1:
            return vol[..., 0]

        # (C,D,H,W)
        if vol.shape[0] == 1:
            return vol[0, ...]  # take first channel

    raise ValueError(f"Unrecognized volume layout: shape={vol.shape}")

def scale_volume(volume, axis, image_size, method="percentile", device="cpu", interpolation="bilinear"):
    # 1. Normalize the layout
    volume = _normalize_volume_layout(volume)  
    
    # 2. Calculate parameters only once (Vectorized)
    vmin, vmax = _volume_scale_params(volume, method=method, p_low=1.0, p_high=99.0)

    # 3. VECTORIZED SCALING (Replaces the 'for s in slice_ids' loop)
    # Instead of iterating, we subtract and divide the entire 3D array in one go
    volume = volume.astype(np.float32)
    volume = (volume - vmin) / (vmax - vmin)
    volume = np.clip(volume, 0.0, 1.0)

    # 4. Conversion to Tensor and Device transfer
    # Assume the chosen axis is already correct or perform a swap if necessary
    if axis != 0:
        volume = np.moveaxis(volume, axis, 0)

    volume = np.ascontiguousarray(volume)
    volume = torch.from_numpy(volume).unsqueeze(1) # [S, 1, H, W]

    # Keep preprocessing on CPU by default so DataLoader workers can overlap it with GPU inference.
    volume = volume.to(device)
    volume = volume.repeat(1, 3, 1, 1) # [S, 3, H, W]
    
    # Interpolation and ImageNet Normalization
    volume = scale_images(volume, image_size=image_size, interpolation=interpolation)

    return volume


   
