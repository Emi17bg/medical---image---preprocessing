from pathlib import Path
import csv

from src.medimg_preprocess.pipeline_single import process_single_image
from src.medimg_preprocess.dataset import check_image_sizes

NOISY_DIR = Path("data/noisy") 
ORIGINAL_DIR = Path("data/original")
OUTPUT_DIR = Path("outputs")

OUTPUT_DIR.mkdir(exist_ok=True) #create output directory if it doesn't exist

print("Validating dataset...")
check_image_sizes(
    original_dir=ORIGINAL_DIR,
    noisy_dir=NOISY_DIR
)
print("Dataset validation completed.\n")

summary = []

for noisy_img in NOISY_DIR.iterdir():
    if noisy_img.suffix.lower() not in [".png", ".jpg", ".jpeg", ".tiff", ".bmp"]:
        continue

    print(f"Processing {noisy_img.name}")

    result = process_single_image(
        noisy_path=noisy_img,
        original_dir=ORIGINAL_DIR,
        output_dir=OUTPUT_DIR
    )

    summary.append(result)

if summary:
    csv_path = OUTPUT_DIR / "summary.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)

    print(f"\nSummary saved to {csv_path}")
else:
    print("No images processed")
