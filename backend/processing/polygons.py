import cv2
import numpy as np
import os
import json

OUTPUT_FOLDER = "outputs"

ROOM_COLORS = [
    (255, 0, 0),      # Blue
    (0, 255, 0),      # Green
    (0, 0, 255),      # Red
    (255, 255, 0),    # Cyan
    (255, 0, 255),    # Magenta
    (0, 255, 255),    # Yellow
    (128, 0, 255),
    (255, 128, 0),
    (0, 128, 255),
    (128, 255, 0)
]


def detect_room_polygons(image_path):

    # Read wall image
    img = cv2.imread(image_path, 0)

    if img is None:
        raise ValueError("Image not found")

    # Detect contours
    contours, hierarchy = cv2.findContours(
        img,
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Convert grayscale to color image
    output_img = cv2.cvtColor(
        img,
        cv2.COLOR_GRAY2BGR
    )

    room_data = []

    room_id = 1

    for cnt in contours:

        # Room color
        color = ROOM_COLORS[
            room_id % len(ROOM_COLORS)
        ]

        # Contour area
        area = cv2.contourArea(cnt)

        # Ignore tiny regions
        if area > 700000:

            # Polygon simplification
            epsilon = 0.01 * cv2.arcLength(
                cnt,
                True
            )

            approx = cv2.approxPolyDP(
                cnt,
                epsilon,
                True
            )

            # Ignore weird polygons
            if len(approx) >= 4 and len(approx) <= 20:

                polygon_points = []

                for point in approx:

                    x, y = point[0]

                    polygon_points.append([
                        int(x),
                        int(y)
                    ])

                # Bounding box
                x, y, w, h = cv2.boundingRect(
                    approx
                )

                center_x = x + w // 2
                center_y = y + h // 2

                # Save room data
                room_data.append({
                    "room_id": room_id,
                    "area": float(area),
                    "center": [
                        center_x,
                        center_y
                    ],
                    "polygon": polygon_points
                })

                # -----------------------------
                # TRANSLUCENT ROOM FILL
                # -----------------------------

                overlay = output_img.copy()

                cv2.fillPoly(
                    overlay,
                    [approx],
                    color
                )

                alpha = 0.20

                output_img = cv2.addWeighted(
                    overlay,
                    alpha,
                    output_img,
                    1 - alpha,
                    0
                )

                # -----------------------------
                # ROOM BORDER
                # -----------------------------

                cv2.polylines(
                    output_img,
                    [approx],
                    True,
                    color,
                    3
                )

                # -----------------------------
                # ROOM LABEL
                # -----------------------------

                cv2.putText(
                    output_img,
                    f"Room {room_id}",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2
                )

                room_id += 1

    # ---------------------------------
    # SAVE POLYGON IMAGE
    # ---------------------------------

    polygon_image_path = os.path.join(
        OUTPUT_FOLDER,
        "polygons.png"
    )

    cv2.imwrite(
        polygon_image_path,
        output_img
    )

    # ---------------------------------
    # SAVE ROOM JSON
    # ---------------------------------

    json_path = os.path.join(
        OUTPUT_FOLDER,
        "room_polygons.json"
    )

    with open(json_path, "w") as f:
        json.dump(room_data, f, indent=4)

    return {
        "polygon_image": polygon_image_path,
        "json_file": json_path,
        "rooms_detected": len(room_data)
    }