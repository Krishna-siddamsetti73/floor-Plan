import cv2
import numpy as np
import os
import json

OUTPUT_FOLDER = "outputs"

ROOM_COLORS = [
    (255, 0, 0),
    (0, 255, 0),
    (0, 0, 255),
    (255, 255, 0),
    (255, 0, 255),
    (0, 255, 255),
    (128, 0, 255),
    (255, 128, 0),
    (0, 128, 255),
    (128, 255, 0)
]


def detect_room_spaces(image_path):

    # ---------------------------------
    # READ IMAGE
    # ---------------------------------

    img = cv2.imread(image_path, 0)

    if img is None:
        raise ValueError("Image not found")

    # ---------------------------------
    # THRESHOLD
    # ---------------------------------

    _, thresh = cv2.threshold(
        img,
        127,
        255,
        cv2.THRESH_BINARY
    )

    # ---------------------------------
    # CLOSE DOOR GAPS
    # ---------------------------------

    kernel = np.ones((15,15), np.uint8)

    closed = cv2.morphologyEx(
        thresh,
        cv2.MORPH_CLOSE,
        kernel
    )

    # ---------------------------------
    # INVERT IMAGE
    # ---------------------------------

    inverted = cv2.bitwise_not(closed)

    # ---------------------------------
    # FLOOD FILL OUTSIDE
    # ---------------------------------

    flood = inverted.copy()

    h, w = flood.shape[:2]

    mask = np.zeros((h + 2, w + 2), np.uint8)

    cv2.floodFill(
        flood,
        mask,
        (0,0),
        0
    )

    # ---------------------------------
    # ROOM MASK
    # ---------------------------------

    room_mask = flood.copy()

    # ---------------------------------
    # CLEAN SMALL NOISE
    # ---------------------------------

    clean_kernel = np.ones((7,7), np.uint8)

    room_mask = cv2.morphologyEx(
        room_mask,
        cv2.MORPH_OPEN,
        clean_kernel
    )

    # ---------------------------------
    # FIND CONTOURS
    # ---------------------------------

    contours, hierarchy = cv2.findContours(
        room_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # ---------------------------------
    # SORT BY AREA
    # ---------------------------------

    contours = sorted(
        contours,
        key=cv2.contourArea,
        reverse=True
    )

    # ---------------------------------
    # OUTPUT IMAGE
    # ---------------------------------

    output_img = cv2.cvtColor(
        room_mask,
        cv2.COLOR_GRAY2BGR
    )

    room_data = []

    room_id = 1

    # ---------------------------------
    # PROCESS CONTOURS
    # ---------------------------------

    for cnt in contours:

        area = cv2.contourArea(cnt)

        # ---------------------------------
        # AREA FILTER
        # ---------------------------------

        if area < 250000:
            continue

        # ---------------------------------
        # BOUNDING BOX
        # ---------------------------------

        x, y, w_box, h_box = cv2.boundingRect(cnt)

        # ---------------------------------
        # ASPECT RATIO FILTER
        # REMOVE THIN STRIPS
        # ---------------------------------

        aspect_ratio = w_box / float(h_box)

        if aspect_ratio > 5 or aspect_ratio < 0.2:
            continue

        # ---------------------------------
        # REMOVE VERY SMALL DIMENSIONS
        # ---------------------------------

        if w_box < 300 or h_box < 300:
            continue

        # ---------------------------------
        # POLYGON SIMPLIFICATION
        # ---------------------------------

        epsilon = 0.01 * cv2.arcLength(
            cnt,
            True
        )

        approx = cv2.approxPolyDP(
            cnt,
            epsilon,
            True
        )

        # ---------------------------------
        # REMOVE OVERLY COMPLEX SHAPES
        # ---------------------------------

        if len(approx) > 30:
            continue

        color = ROOM_COLORS[
            room_id % len(ROOM_COLORS)
        ]

        polygon_points = []

        for point in approx:

            px, py = point[0]

            polygon_points.append([
                int(px),
                int(py)
            ])

        # ---------------------------------
        # ROOM CENTER
        # ---------------------------------

        center_x = x + w_box // 2
        center_y = y + h_box // 2

        # ---------------------------------
        # SAVE ROOM DATA
        # ---------------------------------

        room_data.append({
            "room_id": room_id,
            "area": float(area),
            "center": [
                center_x,
                center_y
            ],
            "polygon": polygon_points
        })

        # ---------------------------------
        # DRAW ROOM FILL
        # ---------------------------------

        overlay = output_img.copy()

        cv2.fillPoly(
            overlay,
            [approx],
            color
        )

        output_img = cv2.addWeighted(
            overlay,
            0.25,
            output_img,
            0.75,
            0
        )

        # ---------------------------------
        # DRAW BORDER
        # ---------------------------------

        cv2.polylines(
            output_img,
            [approx],
            True,
            color,
            3
        )

        # ---------------------------------
        # ROOM LABEL
        # ---------------------------------

        cv2.putText(
            output_img,
            f"Room {room_id}",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        room_id += 1

    # ---------------------------------
    # SAVE ROOM IMAGE
    # ---------------------------------

    image_output_path = os.path.join(
        OUTPUT_FOLDER,
        "room_spaces.png"
    )

    cv2.imwrite(
        image_output_path,
        output_img
    )

    # ---------------------------------
    # SAVE JSON
    # ---------------------------------

    json_output_path = os.path.join(
        OUTPUT_FOLDER,
        "room_spaces.json"
    )

    with open(json_output_path, "w") as f:
        json.dump(room_data, f, indent=4)

    return {
        "room_image": image_output_path,
        "json_file": json_output_path,
        "rooms_detected": len(room_data)
    }