import cv2

def load_grayscale(path): #function to load image in grayscale
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED) #read image in grayscale mode
    if img is None: #check if image failed to load
        raise ValueError(f"Image at path {path} could not be loaded.") #raise error if image could not be loaded
    if len(img.shape) == 3: #check if image has 3 channels
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) #convert to grayscale
    return img #return grayscale image

#Convert the image to grayscale if it is not already