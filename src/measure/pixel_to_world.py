import numpy as np
import cv2


fx = 1016.5119
fy = 1012.4126
cx = 608.9668
cy = 555.5827
camera_matrix = np.array(
    [
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1],
    ],
    dtype=np.float32,
)

dist_coeffs = np.array(
    [
        -0.034315,
        -0.124022,
        0.005422,
        0.006657,
        0.2319865,
    ],
    dtype=np.float32,
)

camera_height = 1000  # 1m


def pixel_to_world(pixel_x, pixel_y, z_distance=camera_height):
    """
    Convert pixel coordinates to real world coordinates
    pixel_x, pixel_y: pixel coordinates from image origin (top-left)
    z_distance: distance from camera in mm
    Returns: (world_x, world_y) in mm
    """
    # Undistort the point
    pts = np.array([[[pixel_x, pixel_y]]], dtype=np.float32)
    pts_undistorted = cv2.undistortPoints(
        pts,
        camera_matrix,
        dist_coeffs,
        P=camera_matrix,
    )

    x_undist, y_undist = pts_undistorted[0][0]

    # Convert to world coordinates
    world_x = (x_undist - cx) * z_distance / fx
    world_y = (y_undist - cy) * z_distance / fy

    return world_x, world_y
