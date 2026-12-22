"""Image transforms — faithful to Eduardo's tuned EyeQ training recipe.

``transform1`` runs on the PIL image *before* the RGB/HSV/LAB colour-space
split; ``transform2`` runs on each resulting array. Augmentations (train) and
the deterministic resize/centre-crop (eval) match
``Main_EyeQuality_tuned_parallel.py`` exactly so results stay comparable.
"""
import torchvision.transforms as transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def train_transform1(crop_size: int = 224):
    """Spatial + colour augmentation applied to the PIL image (train)."""
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.RandomResizedCrop(crop_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(degrees=(-180, +180)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        ]
    )


def eval_transform1(crop_size: int = 224):
    """Deterministic resize + centre crop applied to the PIL image (eval)."""
    return transforms.Compose(
        [
            transforms.Resize(crop_size),
            transforms.CenterCrop(crop_size),
        ]
    )


def tensor_transform2():
    """Per-colour-space array -> normalised tensor (shared by train and eval)."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
