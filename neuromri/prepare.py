"""Select one dataset representation, audit files, and split duplicate groups."""
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn

from . import CLASSES, EXPECTED_COUNTS

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def label_for(path):
    # Prefer recognized class folders; filenames are the documented fallback.
    for part in reversed(path.parts[:-1]):
        for label in CLASSES:
            if norm(part) == norm(label):
                return label
    stem = norm(path.stem)
    for label in sorted(CLASSES, key=len, reverse=True):
        prefix = norm(label)
        if stem.startswith(prefix) and stem[len(prefix):].isdigit():
            return label
    return None


def discover(root, variant="auto"):
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"Data root does not exist: {root}")
    variant = norm(variant)
    original_names = {"original", "originalimages", "originalresolution"}
    resized_names = {"resized224", "resized", "resizedimages"}
    files = []
    for file in sorted(root.rglob("*")):
        if not file.is_file() or file.suffix.lower() not in EXTENSIONS:
            continue
        relative = file.relative_to(root)
        if any(p.startswith(".") or p == "__MACOSX" for p in relative.parts):
            continue
        parts = {norm(p) for p in (root.name, *relative.parts[:-1])}
        rep = "original" if parts & original_names else ("resized224" if parts & resized_names else "unknown")
        files.append((relative, rep))
    available = Counter(rep for _, rep in files)
    if variant == "auto":
        variant = "original" if available["original"] else ("resized224" if available["resized224"] else "unknown")
    if variant not in {"original", "resized224", "unknown"}:
        raise ValueError("variant must be auto, original, resized_224 or unknown")
    selected = [(path, label_for(path)) for path, rep in files if rep == variant]
    unknown = [p.as_posix() for p, label in selected if label is None]
    if unknown:
        raise ValueError(f"Cannot identify class for {len(unknown)} files, e.g. {unknown[:5]}; point root at the class directories.")
    if not selected:
        raise ValueError(f"No images for variant {variant}; discovered representations: {dict(available)}")
    return selected, variant, dict(available)


class DSU:
    def __init__(self, n):
        self.parent = list(range(n))
        self.size = [1] * n
    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x
    def union(self, x, y):
        a, b = self.find(x), self.find(y)
        if a == b:
            return
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]


def square_gray(image, size=32):
    image = ImageOps.exif_transpose(image).convert("L")
    # Ignore constant black letterboxing for duplicate screening only.
    bounds = image.point(lambda v: 255 if v > 5 else 0).getbbox()
    if bounds:
        image = image.crop(bounds)
    return np.asarray(ImageOps.pad(image, (size, size), method=Image.Resampling.LANCZOS, color=0), dtype=np.float32)


def phash(a):
    block = dctn(a, norm="ortho")[:8, :8].ravel()
    median = np.median(block[1:])
    # DC bit is fixed so global brightness has less effect.
    bits = (block > median)
    bits[0] = False
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def orientation_hashes(a, rotation_sweep=()):
    # Canonical reference plus all orthogonal variants; compare all variants
    # of incoming image against stored original-orientation hashes.
    arrays = [a]
    im = Image.fromarray(np.clip(a,0,255).astype(np.uint8))
    for angle in rotation_sweep:
        for sign in (-1,1):
            arrays.append(np.asarray(im.rotate(sign*angle, resample=Image.Resampling.BILINEAR, fillcolor=0), dtype=np.float32))
    return sorted({phash(v) for arr in arrays for k in range(4) for v in (np.rot90(arr, k), np.fliplr(np.rot90(arr, k)))})


class HashIndex:
    """Exact radius <=7 lookup over stored 64-bit hashes via four 16-bit bands.

    If Hamming distance is <=7, at least one band differs by <=1 bit.
    """
    def __init__(self, radius):
        if not 0 <= radius <= 7:
            raise ValueError("hash radius must be 0..7")
        self.radius = radius
        self.buckets = [defaultdict(set) for _ in range(4)]
        self.entries = {}
    def add(self, h, i):
        if h in self.entries:
            return self.entries[h]
        self.entries[h] = i
        for b in range(4):
            self.buckets[b][(h >> (16*b)) & 65535].add(h)
        return i
    def matches(self, h):
        candidates = set()
        for b in range(4):
            part = (h >> (16*b)) & 65535
            candidates.update(self.buckets[b].get(part, ()))
            if self.radius >= 4:
                for bit in range(16):
                    candidates.update(self.buckets[b].get(part ^ (1 << bit), ()))
        return {self.entries[v] for v in candidates if (v ^ h).bit_count() <= self.radius}


def image_record(root, relative, label, use_hash=True, rotation_sweep=()):
    path = root / relative
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    with Image.open(path) as img:
        img.load()
        w, h = img.size
        if min(w, h) < 8:
            raise ValueError("image too small")
        arr = square_gray(img)
        if float(arr.std()) < 0.5:
            raise ValueError("blank or near-constant image")
        return {"path": relative.as_posix(), "label": CLASSES.index(label),
                "class_name": label, "sha256": checksum, "width": w, "height": h,
                "hashes": orientation_hashes(arr, rotation_sweep) if use_hash else [],
                "original_hash": phash(arr) if use_hash else None}


def read_groups(csv_path):
    if csv_path is None:
        return {}
    groups = {}
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not {"path", "group_id"} <= set(reader.fieldnames or []):
            raise ValueError("Group CSV requires path,group_id (root-relative paths)")
        for row in reader:
            path = row["path"].replace("\\", "/")
            group = row["group_id"].strip()
            if group:
                if path in groups and groups[path] != group:
                    raise ValueError(f"Conflicting group IDs for {path}")
                groups[path] = group
    return groups


def allocate(groups, rows, seed, fractions):
    """Greedy multilabel-aware group allocation; large groups cannot be split."""
    rng = random.Random(seed)
    labels = np.array([r["label"] for r in rows])
    total = np.bincount(labels, minlength=len(CLASSES))
    target = np.asarray(fractions)[:, None] * total[None, :]
    assigned = np.zeros_like(target, dtype=float)
    order = [(gid, ids, np.bincount(labels[ids], minlength=len(CLASSES))) for gid, ids in groups.items()]
    rng.shuffle(order)
    order.sort(key=lambda item: -float(np.max(item[2] / np.maximum(total, 1))))
    result = {}
    denom = np.maximum(target, 1.0)
    for gid, ids, counts in order:
        # Minimize change in normalized squared deviation, with penalty
        # for overflowing an already full split.
        delta = (((assigned + counts - target) / denom)**2 - ((assigned - target) / denom)**2).sum(axis=1)
        split = int(np.argmin(delta))
        assigned[split] += counts
        result[gid] = ("train", "val", "test")[split]
    return result


def prepare(root, out, variant="auto", seed=42, val=0.15, test=0.15,
            hash_radius=5, groups_csv=None, allow_partial_groups=False, exact_only=False, rotation_sweep=()):
    if any(not 0 < a <= 20 for a in rotation_sweep):
        raise ValueError("Rotation sweep angles must be between 0 and 20 degrees")
    if min(val, test, 1-val-test) <= 0:
        raise ValueError("train, val, and test fractions must be positive")
    root, out = Path(root).resolve(), Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists; retain the locked split or use a new output filename.")
    selected, chosen, available = discover(root, variant)
    print(f"Discovered {len(selected)} images in {chosen}; representations {available}")
    records, rejected = [], []
    for i, (path, label) in enumerate(selected):
        try:
            records.append(image_record(root, path, label, not exact_only, rotation_sweep))
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            rejected.append({"path": path.as_posix(), "reason": str(exc)})
        if (i+1) % 2000 == 0:
            print(f"Audited {i+1}/{len(selected)} images", flush=True)
    if not records:
        raise ValueError("No valid images")
    dsu = DSU(len(records))
    seen_bytes = {}
    index = HashIndex(hash_radius)
    for i, row in enumerate(records):
        sha = row["sha256"]
        if sha in seen_bytes:
            dsu.union(i, seen_bytes[sha])
        else:
            seen_bytes[sha] = i
        if not exact_only:
            for h in row["hashes"]:
                for j in index.matches(h):
                    dsu.union(i, j)
            dsu.union(i, index.add(row["original_hash"], i))
        if (i+1) % 2000 == 0:
            print(f"Grouped {i+1}/{len(records)} images", flush=True)

    # Conflicting labels in a duplicate component require human review.
    dup_groups = defaultdict(list)
    for i in range(len(records)):
        dup_groups[dsu.find(i)].append(i)
    conflict = {i for ids in dup_groups.values()
                if len({records[j]["label"] for j in ids}) > 1 for i in ids}
    for i in sorted(conflict):
        rejected.append({"path": records[i]["path"], "reason": "cross-label perceptual/exact duplicate candidate; review"})
    # Collapse exact byte duplicates within class. Keep near duplicates as groups.
    kept, old_indices, unique = [], [], set()
    for i, row in enumerate(records):
        if i not in conflict and row["sha256"] not in unique:
            unique.add(row["sha256"])
            kept.append(row)
            old_indices.append(i)
        elif i not in conflict:
            rejected.append({"path": row["path"], "reason": "exact byte duplicate"})
    supplied = read_groups(groups_csv)
    if groups_csv:
        missing = [r["path"] for r in kept if r["path"] not in supplied]
        if missing and not allow_partial_groups:
            raise ValueError(f"Patient/group CSV misses {len(missing)} retained paths, e.g. {missing[:3]}. Explicitly allow partial groups to proceed.")
    by_patient = {}
    # Preserve any patient links carried by excluded duplicate copies too.
    for old, row in enumerate(records):
        patient = supplied.get(row["path"])
        if patient:
            if patient in by_patient:
                dsu.union(old, by_patient[patient])
            else:
                by_patient[patient] = old
    groups = defaultdict(list)
    for new, old in enumerate(old_indices):
        groups[dsu.find(old)].append(new)
    fractions = [1-val-test, val, test]
    assignments = allocate(groups, kept, seed, fractions)
    for gid, ids in groups.items():
        for new in ids:
            row = kept[new]
            row["group_id"] = f"g{gid:07d}"
            row["split"] = assignments[gid]
            row.pop("hashes")
            row.pop("original_hash")
    counts = {s: dict(Counter(r["class_name"] for r in kept if r["split"] == s)) for s in ("train", "val", "test")}
    out.parent.mkdir(parents=True, exist_ok=True)
    audit = {"dataset_doi": "10.17632/pkmft4d27w.1", "variant": chosen,
             "representations_discovered": available, "seed": seed, "requested_fractions": fractions,
             "expected_counts": EXPECTED_COUNTS, "discovered_class_counts": dict(Counter(label for _, label in selected)),
             "retained": len(kept), "excluded": len(rejected), "cross_label_candidates": len(conflict),
             "groups": len(groups), "largest_group": max(map(len, groups.values()), default=0),
             "hash_radius": None if exact_only else hash_radius, "rotation_sweep_degrees": list(rotation_sweep), "counts": counts,
             "patient_group_csv_supplied": bool(groups_csv), "patient_group_coverage": sum(r["path"] in supplied for r in kept)/max(len(kept),1),
             "warning": "Perceptual grouping is heuristic; patient independence is not established unless complete reliable IDs are available."}
    audit_path = out.with_suffix(".audit.json")
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    with out.with_suffix(".excluded.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "reason"])
        writer.writeheader()
        writer.writerows(rejected)
    absent = [(s, label) for s in counts for label in CLASSES if counts[s].get(label, 0) == 0]
    if absent:
        raise ValueError(f"Some classes missing from a split: {absent}; inspect {audit_path}. Do not break duplicate/patient groups just to force coverage.")
    if out.exists():
        raise FileExistsError(f"{out} exists; keep the locked split or specify a new output filename.")
    fields = ["path", "label", "class_name", "split", "group_id", "sha256", "width", "height"]
    with out.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(kept)
    print(json.dumps(audit, indent=2))
    return audit
