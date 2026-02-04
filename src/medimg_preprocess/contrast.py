import cv2

def apply_clahe(img, clip_limit=2.0, tile_grid_size=(8, 8)): #function to apply CLAHE to an image

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size) #create CLAHE object
    
    return clahe.apply(img) #apply CLAHE to image and return result