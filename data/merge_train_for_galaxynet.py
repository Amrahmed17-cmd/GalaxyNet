from pathlib import Path
import shutil
import pandas as pd

# Project layout:
# GalaxyNet/
#   data/train/00000, 00001, 00002
#   data/train/train-00000-of-00003.csv, etc.
#   merge_train.py

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = PROJECT_ROOT / "data" / "train"
OUTPUT_DIR = PROJECT_ROOT / "data" / "train_merged"
IMAGES_DIR = OUTPUT_DIR / "images"
OUTPUT_CSV = OUTPUT_DIR / "train.csv"

SHARDS = [
    ("00000", "train-00000-of-00003.csv"),
    ("00001", "train-00001-of-00003.csv"),
    ("00002", "train-00002-of-00003.csv"),
]

if not SOURCE_DIR.is_dir():
    raise FileNotFoundError(f"Can't find source folder: {SOURCE_DIR}")
if OUTPUT_DIR.exists():
    raise FileExistsError(
        f"Output already exists: {OUTPUT_DIR}\n"
        "Rename or remove that output folder before running again."
    )

records = []
counter = 0
OUTPUT_DIR.mkdir(parents=True)
IMAGES_DIR.mkdir()

try:
    for shard_folder_name, csv_name in SHARDS:
        shard_dir = SOURCE_DIR / shard_folder_name
        csv_path = SOURCE_DIR / csv_name

        if not shard_dir.is_dir():
            raise FileNotFoundError(f"Missing shard image folder: {shard_dir}")
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing shard CSV: {csv_path}")

        df = pd.read_csv(csv_path)
        if not {"image", "label"}.issubset(df.columns):
            raise ValueError(
                f"{csv_name} needs columns 'image' and 'label'. "
                f"Found: {df.columns.tolist()}"
            )

        for row_num, row in df.iterrows():
            csv_image = str(row["image"]).replace("\\", "/")
            filename = Path(csv_image).name

            # Search by basename inside this shard only; require exactly one match.
            matches = list(shard_dir.rglob(filename))
            if len(matches) != 1:
                raise RuntimeError(
                    f"{csv_name}, row {row_num}: expected exactly one "
                    f"{filename} under {shard_dir}, found {len(matches)}. "
                    "No source files have been deleted."
                )

            source_image = matches[0]
            new_name = f"{counter:06d}{source_image.suffix.lower()}"
            shutil.copy2(source_image, IMAGES_DIR / new_name)

            records.append({"image": new_name, "label": row["label"]})
            counter += 1

    combined = pd.DataFrame(records, columns=["image", "label"])
    combined.to_csv(OUTPUT_CSV, index=False)

    # Basic integrity checks
    saved_csv = pd.read_csv(OUTPUT_CSV)
    image_files = [p for p in IMAGES_DIR.iterdir() if p.is_file()]
    if len(image_files) != len(saved_csv) or len(saved_csv) != len(records):
        raise RuntimeError("Verification failed: image count and CSV row count differ.")

    if saved_csv["image"].duplicated().any():
        raise RuntimeError("Verification failed: duplicate output image names.")

    print("\nSUCCESS: merged dataset created.")
    print(f"Images copied: {len(image_files):,}")
    print(f"CSV rows: {len(saved_csv):,}")
    print(f"Images folder: {IMAGES_DIR}")
    print(f"CSV file: {OUTPUT_CSV}")
    print("\nOriginal data/train folder was NOT changed or deleted.")

except Exception:
    shutil.rmtree(OUTPUT_DIR, ignore_errors=True)
    raise
