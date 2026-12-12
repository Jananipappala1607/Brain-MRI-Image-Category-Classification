
from pathlib import Path
import random
import shutil
import hashlib
import csv

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset"
OUTPUT_DIR = PROJECT_DIR / "selected_dataset"
MANIFEST_PATH = PROJECT_DIR / "outputs" / "selection_manifest.csv"

# Dataset settings
CLASSES = ["glioma", "notumor"]
TRAIN_COUNT = 8
TEST_COUNT = 2
SEED = 42

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

rng = random.Random(SEED)


def get_image_hash(file_path):
    """Calculate SHA-256 hash to identify exact duplicate files."""
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def get_images(folder):
    """Get supported image files in sorted order."""
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")

    return sorted(
        file for file in folder.iterdir()
        if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
    )


def select_unique_images(images, required_count, used_hashes):
    """Select images without exact duplicates."""
    candidates = images.copy()
    rng.shuffle(candidates)

    selected = []

    for image in candidates:
        image_hash = get_image_hash(image)

        if image_hash not in used_hashes:
            selected.append((image, image_hash))
            used_hashes.add(image_hash)

        if len(selected) == required_count:
            break

    if len(selected) != required_count:
        raise ValueError(
            f"Could not select {required_count} unique images. "
            "Check the dataset for duplicate files or insufficient images."
        )

    return selected


def main():
    used_hashes = set()
    manifest_rows = []

    # Remove only previously generated Training and Testing folders.
    for split in ["Training", "Testing"]:
        split_folder = OUTPUT_DIR / split
        if split_folder.exists():
            shutil.rmtree(split_folder)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)

    for split, required_count in [
        ("Training", TRAIN_COUNT),
        ("Testing", TEST_COUNT)
    ]:
        print(f"\nPreparing {split} dataset...")

        for class_name in CLASSES:
            source_folder = DATASET_DIR / split / class_name
            destination_folder = OUTPUT_DIR / split / class_name

            images = get_images(source_folder)

            if len(images) < required_count:
                raise ValueError(
                    f"Not enough images in {source_folder}"
                )

            selected = select_unique_images(
                images,
                required_count,
                used_hashes
            )

            destination_folder.mkdir(parents=True, exist_ok=True)

            for image, image_hash in selected:
                destination = destination_folder / image.name
                shutil.copy2(image, destination)

                manifest_rows.append({
                    "split": split,
                    "class": class_name,
                    "filename": image.name,
                    "original_path": str(image),
                    "selected_path": str(destination),
                    "sha256": image_hash,
                    "seed": SEED
                })

            print(f"{class_name}: {len(selected)} images copied")

    # Save selection details for reproducibility.
    with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "split", "class", "filename",
                "original_path", "selected_path",
                "sha256", "seed"
            ]
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    print("\nDataset preparation completed!")
    print(f"Total training images: {TRAIN_COUNT * len(CLASSES)}")
    print(f"Total testing images: {TEST_COUNT * len(CLASSES)}")
    print(f"Selected dataset: {OUTPUT_DIR}")
    print(f"Selection manifest: {MANIFEST_PATH}")
    print("Exact duplicate hashes across selected images: None")


if __name__ == "__main__":
    main()
