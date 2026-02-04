import cv2

def denoise_median(img, ksize=3): #filter to reduce salt and pepper noise in images
    if ksize % 2 == 0:
        raise ValueError("Kernel size must be odd for median filter.")
    return cv2.medianBlur(img, ksize)

def denoise_gaussian(img, ksize=3, sigma=0): #filter to reduce Gaussian noise in images
    if ksize % 2 == 0:
        raise ValueError("Kernel size must be odd for Gaussian filter.")
    return cv2.GaussianBlur(img, (ksize, ksize), sigma)