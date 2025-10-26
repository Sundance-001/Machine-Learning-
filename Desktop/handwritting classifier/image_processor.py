import cv2


def preprocess_digit_image(img_path, scaler=None, size=8, show_steps=False):
    
   
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Image not found at path: {img_path}")

   
    _, thresh = cv2.threshold(img, 120, 255, cv2.THRESH_BINARY_INV)


    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
        digit_crop = thresh[y:y+h, x:x+w]
    else:
        digit_crop = thresh 

    resized = cv2.resize(digit_crop, (size, size), interpolation=cv2.INTER_AREA)

 
    processed = 16 - (resized / 16.0)  # invert + scale
    flattened = processed.flatten().reshape(1, -1)

    
    if scaler is not None:
        flattened = scaler.transform(flattened)

    if show_steps:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(9, 3))
        axes[0].imshow(img, cmap='gray'); axes[0].set_title("Original")
        axes[1].imshow(thresh, cmap='gray'); axes[1].set_title("Thresholded")
        axes[2].imshow(resized, cmap='gray'); axes[2].set_title("Final 8x8")
        plt.show()

    return flattened
