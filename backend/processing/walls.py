import cv2
import numpy as np
import os

OUTPUT_FOLDER = "outputs"

def extract_walls(image_path):

    # Read image
    img = cv2.imread(image_path, 0)

    if img is None:
        raise ValueError("Image not found")

    # Morphological closing
    kernel = np.ones((3,3), np.uint8)

    closed = cv2.morphologyEx(
        img,
        cv2.MORPH_CLOSE,
        kernel
    )

    # Detect ALL contours
    contours, hierarchy = cv2.findContours(
        closed,
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Blank canvas
    mask = np.zeros_like(img)

    # Draw only meaningful contours
    for cnt in contours:

        area = cv2.contourArea(cnt)

        # Ignore tiny noise
        if area > 100:

            cv2.drawContours(
                mask,
                [cnt],
                -1,
                255,
                thickness=2
            )

    # Save output
    output_path = os.path.join(
        OUTPUT_FOLDER,
        "walls.png"
    )

    cv2.imwrite(output_path, mask)

    return output_path