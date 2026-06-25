from src.data.base import HieraDataset, Sample
from src.utils.utils import load_npz
from src.data.base import CategoryEncoder

import glob
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional


def milk10k_feature_dim(embedding_dim: int) -> int:
    return 2 * int(embedding_dim) + 18


def milk10k_feature_slices(embedding_dim: int):
    embedding_dim = int(embedding_dim)
    clin_monet = slice(embedding_dim, embedding_dim + 7)
    derm_monet = slice(2 * embedding_dim + 7, 2 * embedding_dim + 14)
    patient = slice(2 * embedding_dim + 14, 2 * embedding_dim + 18)
    return clin_monet, derm_monet, patient


class MILK10kDataset(HieraDataset):
    def __init__(
            self,
            root
    ):
        self.root = root
        self.image_paths = glob.glob(root+"/*/*")
        self.to_tensor = transforms.ToTensor()

    
    def is3d(self) -> bool:
        return False

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> Sample:
        image_path = self.image_paths[index]  # x is torch.Tensor [C,H,W], y is usually shape (1,) array-like
        uid = f"{image_path.split("/")[-1].split(".")[0]}"

        img = Image.open(image_path)
        x = self.to_tensor(img)  # float32, (C,H,W), [0,1]


        return Sample(uid=uid, x=x, y=None, meta=None)
    
class MILK10kEmbeddingDatasetFast(Dataset):
    """
    Same output as your MILK10kEmbeddingDataset, but optimized:
      - No pandas ops in __getitem__
      - Precomputed lesion-wise arrays
      - Optional embedding cache
    """
    def __init__(
        self,
        images_df: pd.DataFrame,
        labels_df: pd.DataFrame,
        embeddingdir,
        embedding_dim: int = 768,
        image_type_order=("clinical: close-up", "dermoscopic"),
        cache_embeddings: bool = False,
        preload_embeddings: bool = False,   # load all embeddings at init (fastest if feasible)
    ):
        super().__init__()
        self.embeddingdir = Path(embeddingdir)
        self.embedding_dim = int(embedding_dim)
        self.feature_dim = milk10k_feature_dim(self.embedding_dim)
        self.image_type_order = tuple(image_type_order)

        self.monet_cols = [
            "MONET_ulceration_crust",
            "MONET_hair",
            "MONET_vasculature_vessels",
            "MONET_erythema",
            "MONET_pigmented",
            "MONET_gel_water_drop_fluid_dermoscopy_liquid",
            "MONET_skin_markings_pen_ink_purple_pen",
        ]

        # Work on a copy; normalize dtypes once
        df = images_df.copy()

        # Ensure consistent string types for grouping/keys
        df["lesion_id"] = df["lesion_id"].astype(str)
        df["isic_id"] = df["isic_id"].astype(str)
        df["image_type"] = df["image_type"].astype(str)

        # Encoders
        self.sex_encoder = CategoryEncoder.from_series(df["sex"].fillna("unknown"))
        self.site_encoder = CategoryEncoder.from_series(df["site"].fillna("unknown"))

        # Build label lookup (lesion_id -> y[11])
        label_cols = [c for c in labels_df.columns if c != "lesion_id"]
        labels_df = labels_df.copy()
        labels_df["lesion_id"] = labels_df["lesion_id"].astype(str)
        y_map: Dict[str, np.ndarray] = {
            lid: row.astype(np.float32)
            for lid, row in zip(labels_df["lesion_id"].values, labels_df[label_cols].to_numpy())
        }

        # Filter df to only lesions present in labels (optional but usually correct)
        df = df[df["lesion_id"].isin(y_map.keys())].copy()

        # Precompute per-row numeric arrays for faster access
        # (monet is already float-ish; force once)
        monet_mat = df[self.monet_cols].to_numpy(dtype=np.float32)

        # patient meta components; keep as float32 arrays
        age = pd.to_numeric(df["age_approx"], errors="coerce").to_numpy(dtype=np.float32)
        skin = pd.to_numeric(df["skin_tone_class"], errors="coerce").to_numpy(dtype=np.float32)
        sex_code = np.array([self.sex_encoder.encode(v if pd.notna(v) else "unknown") for v in df["sex"]], dtype=np.float32)
        site_code = np.array([self.site_encoder.encode(v if pd.notna(v) else "unknown") for v in df["site"]], dtype=np.float32)

        # Store row-level fields in arrays aligned with df rows
        isic_ids = df["isic_id"].to_numpy()
        lesion_ids = df["lesion_id"].to_numpy()
        image_types = df["image_type"].to_numpy()

        # Build lesion-wise index: for each lesion, pick first row for each required image_type
        # We'll store: lesion_id, isic_id for each type, monet for each type, patient_meta from first type row
        lesion_list: List[str] = []
        clin_isic: List[str] = []
        derm_isic: List[str] = []
        clin_monet: List[np.ndarray] = []
        derm_monet: List[np.ndarray] = []
        patient_meta: List[np.ndarray] = []
        ys: List[np.ndarray] = []

        # Map (lesion_id -> indices of rows)
        # Using pandas groupby once is OK; all heavy work is done here, not in __getitem__
        grouped = df.reset_index(drop=True).groupby("lesion_id", sort=False).indices

        t0, t1 = self.image_type_order  # expected order

        for lid, idxs in grouped.items():
            # find first row index for each type
            idxs_arr = np.array(list(idxs), dtype=np.int64)

            # boolean masks for the two types
            m0 = (image_types[idxs_arr] == t0)
            m1 = (image_types[idxs_arr] == t1)
            if not m0.any() or not m1.any():
                # skip incomplete lesions
                continue

            i0 = idxs_arr[np.argmax(m0)]  # first occurrence
            i1 = idxs_arr[np.argmax(m1)]

            lesion_list.append(lid)
            clin_isic.append(isic_ids[i0])
            derm_isic.append(isic_ids[i1])
            clin_monet.append(monet_mat[i0])
            derm_monet.append(monet_mat[i1])

            pm = np.array([age[i0], sex_code[i0], skin[i0], site_code[i0]], dtype=np.float32)
            patient_meta.append(pm)

            ys.append(y_map[lid])

        # Convert to numpy arrays for fast indexing
        self.lesion_ids = np.array(lesion_list, dtype=object)
        self.clin_isic = np.array(clin_isic, dtype=object)
        self.derm_isic = np.array(derm_isic, dtype=object)
        self.clin_monet = np.stack(clin_monet).astype(np.float32)  # [N, 7]
        self.derm_monet = np.stack(derm_monet).astype(np.float32)  # [N, 7]
        self.patient_meta = np.stack(patient_meta).astype(np.float32)  # [N, 4]
        self.y = np.stack(ys).astype(np.float32)  # [N, 11]

        # Optional embedding cache
        self._emb_cache: Optional[Dict[str, np.ndarray]] = {} if cache_embeddings else None

        # Optional preload embeddings into a dict (fastest, uses RAM)
        self._preloaded: Optional[Dict[str, np.ndarray]] = None
        if preload_embeddings:
            self._preloaded = {}
            all_isic = np.unique(np.concatenate([self.clin_isic, self.derm_isic]).astype(str))
            for isic in all_isic:
                path = self.embeddingdir / f"{isic}.npz"
                emb = self._load_embedding(path)
                self._preloaded[isic] = emb

    def __len__(self) -> int:
        return len(self.lesion_ids)

    def _load_embedding(self, path: Path) -> np.ndarray:
        emb = load_npz(path, only_x=True).astype(np.float32).reshape(-1)
        if emb.size != self.embedding_dim:
            raise ValueError(
                f"Embedding at {path} has dim {emb.size}, expected {self.embedding_dim}. "
                "Check experiments/MILK10k/config.py BACKBONE and EMBEDDING_DIM."
            )
        return emb

    def _get_embedding(self, isic_id: str) -> np.ndarray:
        isic_id = str(isic_id)

        if self._preloaded is not None:
            return self._preloaded[isic_id]

        if self._emb_cache is not None and isic_id in self._emb_cache:
            return self._emb_cache[isic_id]

        path = self.embeddingdir / f"{isic_id}.npz"
        emb = self._load_embedding(path)

        if self._emb_cache is not None:
            self._emb_cache[isic_id] = emb

        return emb

    def __getitem__(self, idx: int):
        # pure indexing, no pandas
        clin_emb = self._get_embedding(self.clin_isic[idx])
        derm_emb = self._get_embedding(self.derm_isic[idx])

        x = np.concatenate(
            [clin_emb, self.clin_monet[idx], derm_emb, self.derm_monet[idx], self.patient_meta[idx]],
            axis=0,
        ).astype(np.float32)

        return torch.from_numpy(x), torch.from_numpy(self.y[idx]), str(self.lesion_ids[idx])
    
class ImputeAndStandardizeMetaWrapper(Dataset):
    """
    Wrap base dataset, fold-safely:
      - imputes patient_meta (age, skin) using train median
      - standardizes MONET (7+7 dims) and patient_meta (4 dims) using train mean/std
    """
    def __init__(self, base_ds, train_idx, embedding_dim: Optional[int] = None):
        self.ds = base_ds
        self.train_idx = np.asarray(train_idx)
        self.embedding_dim = int(embedding_dim if embedding_dim is not None else base_ds.embedding_dim)
        self.total_dim = milk10k_feature_dim(self.embedding_dim)

        # slices
        self.clin_monet, self.derm_monet, self.patient = milk10k_feature_slices(self.embedding_dim)
        self.age_idx = self.patient.start
        self.skin_idx = self.patient.start + 2

        # --------- imputation stats (train only) ----------
        ages, skins = [], []
        for i in self.train_idx:
            x, _, _ = self.ds[i]
            age = x[self.age_idx].item()
            skin = x[self.skin_idx].item()
            if np.isfinite(age): ages.append(age)
            if np.isfinite(skin): skins.append(skin)
        self.age_fill = float(np.median(ages)) if len(ages) else 0.0
        self.skin_fill = float(np.median(skins)) if len(skins) else 0.0

        # --------- standardization stats (train only) ----------
        # Collect only the meta parts (small, so OK to materialize)
        meta_rows = []
        for i in self.train_idx:
            x, _, _ = self.ds[i]
            x = x.clone()

            # impute first so mean/std are computed on clean data
            if not torch.isfinite(x[self.age_idx]): x[self.age_idx] = self.age_fill
            if not torch.isfinite(x[self.skin_idx]): x[self.skin_idx] = self.skin_fill
            x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

            m = torch.cat([x[self.clin_monet], x[self.derm_monet], x[self.patient]], dim=0)  # 7+7+4=18
            meta_rows.append(m.unsqueeze(0))

        M = torch.cat(meta_rows, dim=0).float()  # [N_train, 18]
        mean = M.mean(dim=0)
        std = M.std(dim=0, unbiased=False)
        std = torch.clamp(std, min=1e-6)

        self.meta_mean = mean
        self.meta_std = std

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        x, y, lid = self.ds[idx]
        x = x.clone()

        # impute
        if not torch.isfinite(x[self.age_idx]): x[self.age_idx] = self.age_fill
        if not torch.isfinite(x[self.skin_idx]): x[self.skin_idx] = self.skin_fill
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        # standardize only the meta part (18 dims)
        meta = torch.cat([x[self.clin_monet], x[self.derm_monet], x[self.patient]], dim=0).float()
        meta = (meta - self.meta_mean) / self.meta_std

        # write back
        x[self.clin_monet] = meta[0:7].to(x.dtype)
        x[self.derm_monet] = meta[7:14].to(x.dtype)
        x[self.patient]    = meta[14:18].to(x.dtype)

        return x, y, lid
