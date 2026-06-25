from src.data.base import HieraDataset, Sample

import medmnist
from medmnist import INFO

from torchvision import transforms


class MedMNIST2DAdapter(HieraDataset):
    def __init__(
            self,
            dataset_name,
            split,
            root,
            download=True
    ):
        info = INFO[dataset_name]
        DataClass = getattr(medmnist, info["python_class"])
        self.dataset_name = dataset_name
        self.split = split
        self.root = root
        self.info = info
        self.base = DataClass(split=split, root=root, transform=transforms.ToTensor(), download=download)

    def is3d(self) -> bool:
        return False

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> Sample:
        x, y = self.base[index]  # x is torch.Tensor [C,H,W], y is usually shape (1,) array-like
        uid = f"{self.dataset_name}:{self.split}:{index:06d}"

        meta = {
            "dataset": self.dataset_name,
            "split": self.split,
            "index": index,
            "task": self.info.get("task"),
            "n_channels": int(x.shape[0]),
        }

        return Sample(uid=uid, x=x, y=y, meta=meta)

class MedMNIST3DAdapter(HieraDataset):
    def __init__(self, dataset_name, split, root, download = True):
        info = INFO[dataset_name]
        DataClass = getattr(medmnist, info["python_class"])

        self.dataset_name = dataset_name
        self.split = split
        self.root = root
        self.info = info
        self.base = DataClass(split=split, root=root, download=download)

    @property
    def is3d(self) -> bool:
        return True

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> Sample:
        vol, y = self.base[index]   # vol is numpy-like, y is numpy-like

        # vol = np.asarray(vol)       # ensure numpy
        uid = f"{self.dataset_name}:{self.split}:{index:06d}"

        meta = {
            "dataset": self.dataset_name,
            "split": self.split,
            "index": index,
            "task": self.info.get("task"),
            "orig_shape": tuple(vol.shape),
            "dtype": str(vol.dtype),
        }

        return Sample(uid=uid, x=vol, y=y, meta=meta)