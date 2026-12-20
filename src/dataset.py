"""Torch-compatible RAF-DB dataset preserving the manifest and random seed."""
import numpy as np
from .manifest import read_rgb
from .preprocessing import ImageProcessor, augment, normalize


class RAFDBDataset:
    # Map-style dataset (duck-typed) compatible with torch.utils.data.DataLoader.
    def __init__(self, manifest, split, pipeline, seed=42, config=None, *, verify_images=False):
        self.manifest = manifest
        self.samples = manifest.split(split)
        self.split = split
        self.processor = ImageProcessor(pipeline, config)
        self.seed = int(seed)
        if self.seed < 0:
            raise ValueError("Seed must be nonnegative.")
        self.epoch = 0
        self.verify_images = verify_images

    def __len__(self):
        return len(self.samples)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        if self.epoch < 0:
            raise ValueError("Epoch must be nonnegative.")

    def __getitem__(self, index):
        import torch
        sample = self.samples[index]
        rgb = self.processor(read_rgb(self.manifest, sample, verify=self.verify_images))
        if self.split == "train":
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
            rgb = augment(rgb, rng, self.processor.config["augmentation"])
        return torch.from_numpy(normalize(rgb, self.processor.config)), sample.label


def make_loaders(manifest, pipeline, *, seed=42, batch_size=32, num_workers=0,
                 pin_memory=False, include_test=False, config=None, verify_images=False):
    """Use separate sampler generators, no persistent workers (set_epoch propagates).
    Test is opt-in so pilot cannot accidentally iterate over the held-out set.
    """
    import torch
    from torch.utils.data import DataLoader

    if batch_size < 1 or seed < 0 or num_workers < 0:
        raise ValueError("Invalid batch size, seed, or worker count.")
    loaders = {}
    for i, split in enumerate(("train", "val", "test") if include_test else ("train", "val")):
        dataset = RAFDBDataset(manifest, split, pipeline, seed, config, verify_images=verify_images)
        generator = torch.Generator().manual_seed(seed + 1_000 * i)
        loaders[split] = DataLoader(dataset, batch_size=batch_size, shuffle=(split == "train"),
                                    num_workers=num_workers, pin_memory=pin_memory,
                                    persistent_workers=False, drop_last=False, generator=generator)
    return loaders
