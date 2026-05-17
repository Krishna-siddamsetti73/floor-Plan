import cv2
import os

OUTPUT_FOLDER = "outputs"

def preprocess_image(image_path):

    # Read image
    img = cv2.imread(image_path)

    if img is None:
        raise ValueError("Image not found")

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Apply threshold
    _, thresh = cv2.threshold(
        gray,
        200,
        255,
        cv2.THRESH_BINARY_INV
    )

    # Save output
    output_path = os.path.join(
        OUTPUT_FOLDER,
        "preprocessed.png"
    )

    cv2.imwrite(output_path, thresh)

    return output_path