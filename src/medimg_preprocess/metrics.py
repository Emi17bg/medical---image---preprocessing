import cv2
import numpy as np

def histogram(img_gray):
    hist = cv2.calcHist([img_gray], [0], None, [256], [0, 256])
    return hist

def extreme_ratio(img_gray):
  total = img_gray.size
  zeros = np.sum(img_gray == 0)
  ones = np.sum(img_gray == 255)      
  return (zeros + ones) / total     

def intensity_std(img_gray):
    return float(np.std(img_gray))      

def entropy(img_gray): 
   hist = np.bincount(img_gray.ravel(), minlength=256).astype(np.float64)
   p = hist/hist.sum()
   p = p[p > 0] #evitar log(0)
   return float(-np.sum(p * np.log2(p))) #formula de Shannon

def should_apply_clahe(psnr_den, psnr_enh, entropy_den, entropy_enh, std_den, std_enh, psnr_threshold=10.0, entropy_gain_min=0.2, std_gain_min=0.1):
   if psnr_den >= psnr_threshold:
       return False
   if psnr_enh <= psnr_den:
       return False 
   if (entropy_enh - entropy_den) < entropy_gain_min:
       return False 
   if (std_enh - std_den) < std_gain_min:
       return False
   return True                                                         