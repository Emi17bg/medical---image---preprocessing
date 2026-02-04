from pathlib import Path
import cv2
import matplotlib.pyplot as plt

from .io import load_grayscale
from .metrics import extreme_ratio, intensity_std, entropy, should_apply_clahe
from .filters import denoise_median, denoise_gaussian
from .contrast import apply_clahe


def process_single_image(noisy_path, original_dir, output_dir):
    noisy_path = Path(noisy_path)
    original_dir = Path(original_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    img = load_grayscale(noisy_path) #convert to grayscale
    orig = load_grayscale(original_dir / noisy_path.name)

    er = extreme_ratio(img) #calculate extreme ratio

    if er > 0.01:
        den = denoise_median(img, ksize=3)
    else:
        den = denoise_gaussian(img, ksize=5, sigma=0)

    enh = apply_clahe(den) #apply CLAHE to denoised image

    psnr_den = cv2.PSNR(orig, den)
    psnr_enh = cv2.PSNR(orig, enh)

    entropy_den = entropy(den)
    entropy_enh = entropy(enh)

    std_den = intensity_std(den)
    std_enh = intensity_std(enh)

    use_clahe = should_apply_clahe( 
        psnr_den=psnr_den,
        psnr_enh=psnr_enh,
        entropy_den=entropy_den,
        entropy_enh=entropy_enh,
        std_den=std_den,
        std_enh=std_enh,
    ) #decide whether to use CLAHE or not

    final_img = enh if use_clahe else den
    decision = "denoise + CLAHE" if use_clahe else "denoise only"

    fig, ax = plt.subplots(1, 4, figsize=(16, 4)) #create figure with 4 subplots

    ax[0].imshow(orig, cmap="gray")
    ax[0].set_title("Original")
    ax[0].axis("off")

    ax[1].imshow(img, cmap="gray")
    ax[1].set_title("Noisy")
    ax[1].axis("off")

    ax[2].imshow(den, cmap="gray")
    ax[2].set_title(f"Denoised\nPSNR {psnr_den:.2f}")
    ax[2].axis("off")

    ax[3].imshow(final_img, cmap="gray")
    ax[3].set_title(f"{decision}\nPSNR {cv2.PSNR(orig, final_img):.2f}")
    ax[3].axis("off")

    save_path = output_dir / f"compare_{noisy_path.stem}.png"
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

    return {
        "image_name": noisy_path.name,
        "decision": decision,
        "psnr_den": psnr_den,
        "psnr_final": cv2.PSNR(orig, final_img),
    }
       
