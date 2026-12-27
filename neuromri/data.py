import hashlib
import random
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms as T
from torchvision.transforms import functional as TF
from . import CLASSES

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class PadSquare:
    def __init__(self, size):
        self.size = size
    def __call__(self, img):
        return ImageOps.pad(img, (self.size, self.size), method=Image.Resampling.BICUBIC, color=(0, 0, 0))


class MRIIntensity:
    def __init__(self, gamma, noise_std, noise_p):
        self.gamma, self.noise_std, self.noise_p = gamma, noise_std, noise_p
    def __call__(self, x):
        if self.gamma:
            x = x.clamp(0, 1).pow(random.uniform(1-self.gamma, 1+self.gamma))
        if random.random() < self.noise_p:
            # Noise only on non-black foreground; channels share the noise.
            noise = torch.randn_like(x[:1]) * self.noise_std
            mask = x.mean(dim=0, keepdim=True) > 0.02
            x = (x + noise * mask).clamp(0, 1)
        return x


def build_transform(config, training=False):
    size = config["data"]["image_size"]
    a = config["augment"]
    ops = [PadSquare(size)]
    if training:
        ops.extend([
            T.RandomAffine(a["rotation"], translate=(a["translate"],)*2, scale=tuple(a["scale"]),
                           interpolation=T.InterpolationMode.BILINEAR, fill=0),
            T.RandomHorizontalFlip(p=a["horizontal_flip"]),
            T.ColorJitter(brightness=a["brightness"], contrast=a["contrast"]),
        ])
    ops.append(T.ToTensor())
    if training:
        ops.append(MRIIntensity(a["gamma"], a["noise_std"], a["noise_p"]))
    ops.append(T.Normalize(config["data"].get("mean", MEAN), config["data"].get("std", STD)))
    return T.Compose(ops)


def manifest_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_manifest(path, external=False):
    if not Path(path).is_file():
        raise FileNotFoundError(f"Missing manifest {path}. Run python -m neuromri prepare --root <extracted dataset> --out {path}")
    frame = pd.read_csv(path, keep_default_na=False)
    required = {"path", "label", "class_name", "group_id", "split", "sha256"}
    if not required <= set(frame.columns):
        raise ValueError(f"Manifest missing columns: {required-set(frame.columns)}")
    if frame.empty or frame.path.duplicated().any():
        raise ValueError("Manifest empty or duplicate paths")
    if (frame.group_id == "").any() or (frame.sha256 == "").any():
        raise ValueError("Empty group or checksum")
    for row in frame.itertuples():
        if not 0 <= int(row.label) < len(CLASSES) or CLASSES[int(row.label)] != row.class_name:
            raise ValueError(f"Label mismatch: {row.path}")
        p = Path(row.path)
        if p.is_absolute() or ".." in p.parts:
            raise ValueError(f"Unsafe manifest path: {p}")
    if not external:
        if set(frame.split) != {"train", "val", "test"}:
            raise ValueError("Exactly train, val, test splits required")
        for field in ["group_id", "sha256"]:
            if frame.groupby(field).split.nunique().max() > 1:
                raise ValueError(f"Leakage: {field} crosses splits")
        for split in ("train", "val", "test"):
            if set(frame.loc[frame.split == split, "label"]) != set(range(len(CLASSES))):
                raise ValueError(f"Missing class in {split}")
    return frame


def verify_files(root, frame):
    root = Path(root).resolve()
    for row in frame.itertuples():
        path = (root / row.path).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Invalid or missing file: {row.path}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row.sha256:
            raise ValueError(f"File content changed since manifest creation: {row.path}")


class MRIDataset(Dataset):
    def __init__(self, root, frame, transform):
        self.root = Path(root).resolve()
        self.frame = frame.reset_index(drop=True)
        self.transform = transform
    def __len__(self):
        return len(self.frame)
    def __getitem__(self, index):
        row = self.frame.iloc[index]
        path = (self.root / row.path).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"Path escaped root: {path}")
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            x = self.transform(image)
        return x, int(row.label), row.path


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def class_weights(frame, power):
    counts = np.bincount(frame.label.astype(int), minlength=len(CLASSES)).astype(float)
    if np.any(counts == 0):
        raise ValueError("All classes must be in training split")
    weights = (counts.mean()/counts)**power
    return torch.tensor(weights / weights.mean(), dtype=torch.float32)


def make_loader(cfg, frame, train=False, epoch=0):
    d = cfg["data"]
    dataset = MRIDataset(d["root"], frame, build_transform(cfg, train))
    generator = torch.Generator().manual_seed(cfg["train"]["seed"] + epoch * 31 + (0 if train else 11))
    sampler = None
    if train and d["balance"] == "sampler":
        weights = class_weights(frame, d["balance_power"])
        sampler = WeightedRandomSampler(weights[frame.label.to_numpy(dtype=int)].double(),
                                        len(dataset), replacement=True, generator=generator)
    return DataLoader(dataset, batch_size=d["batch_size"], shuffle=train and sampler is None,
                      sampler=sampler, num_workers=d["workers"], pin_memory=torch.cuda.is_available(),
                      worker_init_fn=seed_worker, generator=generator, drop_last=False)
