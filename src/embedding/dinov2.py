from pathlib import Path

import torch
import timm


def build_dinov2_from_cfg(model_cfg, image_size, device="cuda"):
    """
    Build a DINOv2 backbone through timm.

    Expected model_cfg keys:
      - model_name: timm model name, e.g. "vit_small_patch14_dinov2"
      - pretrained: whether timm should load pretrained weights from its default source
      - checkpoint_path: optional local checkpoint file to load with timm's pretrained loader
      - model_img_size: optional model/input size; defaults to image_size
      - model_kwargs: optional extra kwargs forwarded to timm.create_model
    """
    model_name = model_cfg.get("model_name", "vit_small_patch14_dinov2")
    checkpoint_path = model_cfg.get("checkpoint_path")
    pretrained = model_cfg.get("pretrained", checkpoint_path is None)
    pretrained_cfg_overlay = dict(model_cfg.get("pretrained_cfg_overlay", {}))

    if checkpoint_path:
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"DINOv2 checkpoint not found: {checkpoint_path}. "
                "Run `python scripts/download_dinov2_weights.py` from the repository root first."
            )
        pretrained = True
        pretrained_cfg_overlay["file"] = str(checkpoint_path)

    model_kwargs = dict(model_cfg.get("model_kwargs", {}))
    model_kwargs.setdefault("num_classes", 0)
    if image_size is not None:
        model_kwargs.setdefault("img_size", model_cfg.get("model_img_size", image_size))

    create_kwargs = {
        "pretrained": pretrained,
        **model_kwargs,
    }
    if pretrained_cfg_overlay:
        create_kwargs["pretrained_cfg_overlay"] = pretrained_cfg_overlay

    model = timm.create_model(model_name, **create_kwargs)
    model.eval().to(device)
    return model


def embed_dinov2_batch(model, x, pool="cls"):
    """
    x: [B,3,H,W] normalized tensor
    returns: emb [B, C]
    """
    with torch.no_grad():
        features = model.forward_features(x)

    if isinstance(features, dict):
        if pool in {"cls", "token"}:
            if "x_norm_clstoken" in features:
                return features["x_norm_clstoken"]
            if "cls_token" in features:
                return features["cls_token"]
        if pool == "patch_mean":
            if "x_norm_patchtokens" in features:
                return features["x_norm_patchtokens"].mean(dim=1)
            if "patch_tokens" in features:
                return features["patch_tokens"].mean(dim=1)
        if "x" in features:
            features = features["x"]
        else:
            raise ValueError(f"Unsupported DINOv2 feature dict keys: {sorted(features.keys())}")

    if features.ndim == 4:
        return features.mean(dim=(2, 3))

    if features.ndim != 3:
        raise ValueError(f"Expected DINOv2 features with 3 or 4 dims, got shape {tuple(features.shape)}")

    if pool in {"cls", "token"}:
        return features[:, 0]
    if pool == "patch_mean":
        prefix_tokens = int(getattr(model, "num_prefix_tokens", 1))
        return features[:, prefix_tokens:].mean(dim=1)
    if pool in {"all_mean", "token_mean"}:
        return features.mean(dim=1)
    if pool in {"timm", "head"}:
        return model.forward_head(features, pre_logits=True)

    raise ValueError("pool must be one of: 'cls', 'patch_mean', 'all_mean', 'token_mean', 'timm', 'head'")
