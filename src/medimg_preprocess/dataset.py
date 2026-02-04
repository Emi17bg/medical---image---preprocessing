from pathlib import Path
import cv2


def check_image_sizes(original_dir, noisy_dir):
    
    original_dir = Path(original_dir)
    noisy_dir = Path(noisy_dir)

    image_extensions = {".png", ".jpg", ".jpeg", ".tiff", ".bmp"}

    original_images = {
        p.name: p
        for p in original_dir.iterdir() #read all files in original directory
        if p.suffix.lower() in image_extensions #filter by image extensions
    }

    noisy_images = {
        p.name: p
        for p in noisy_dir.iterdir()
        if p.suffix.lower() in image_extensions
    }

    missing_in_noisy = set(original_images) - set(noisy_images) #images in original but not in noisy
    missing_in_original = set(noisy_images) - set(original_images) #images in noisy but not in original

    if missing_in_noisy:
        print("Images missing in noisy directory:")
        for name in missing_in_noisy:
            print(name)

    if missing_in_original:
        print("Images missing in original directory:")
        for name in missing_in_original:
            print(name)

    size_mismatches = [] #list to hold names of images with size mismatches

    for name in original_images.keys() & noisy_images.keys(): #keys presents only the names
        orig = cv2.imread(str(original_images[name]))
        noisy = cv2.imread(str(noisy_images[name]))

        if orig is None or noisy is None:
            print(f"Error loading image pair: {name}")
            continue

        if orig.shape[:2] != noisy.shape[:2]:
            size_mismatches.append(name)

    if size_mismatches:
        print("Images with size mismatches:")
        for name in size_mismatches:
            print(name)
    else:
        print("All image pairs match in size.")

    if not missing_in_noisy and not missing_in_original and not size_mismatches:
        print("Dataset validation passed successfully.")


if __name__ == "__main__":
    check_image_sizes(
        original_dir="data/original",
        noisy_dir="data/noisy"
    )





