from src.measure.pixel_to_world import *

import cv2
import numpy as np
from math import sqrt


def calculate_mask_area_mm2(mask, z_distance=camera_height):
    """
    Calculate the real-world area of a segmentation mask in mm²
    mask: binary mask (0s and 1s)
    z_distance: distance from camera in mm
    Returns: area in mm²
    """
    # Get all pixel coordinates where mask is True
    y_coords, x_coords = np.where(mask > 0)

    if len(x_coords) == 0:
        return 0.0

    # Calculate the area by converting each pixel to world coordinates
    # and estimating the area per pixel

    # Sample a few pixels to estimate pixel size in world coordinates
    sample_size = min(100, len(x_coords))
    indices = np.random.choice(len(x_coords), sample_size, replace=False)

    pixel_areas = []
    for i in indices:
        x, y = x_coords[i], y_coords[i]

        # Get world coordinates for this pixel and its neighbors
        wx1, wy1 = pixel_to_world(x, y, z_distance)
        wx2, wy2 = pixel_to_world(x + 1, y, z_distance)
        wx3, wy3 = pixel_to_world(x, y + 1, z_distance)

        # Calculate area of this pixel in world coordinates
        # Area = |dx * dy| where dx and dy are the world coordinate differences
        dx = abs(wx2 - wx1)
        dy = abs(wy3 - wy1)
        pixel_area = dx * dy
        pixel_areas.append(pixel_area)

    # Use average pixel area
    avg_pixel_area = np.mean(pixel_areas)

    # Total area = number of pixels * average area per pixel
    total_pixels = np.sum(mask > 0)
    total_area_mm2 = total_pixels * avg_pixel_area

    return total_area_mm2


def calculate_contour_area_mm2(contour, z_distance=camera_height):
    """
    Calculate the real-world area of a contour in mm² using the shoelace formula
    contour: OpenCV contour
    z_distance: distance from camera in mm
    Returns: area in mm²
    """
    if len(contour) < 3:
        return 0.0

    # Convert contour points to world coordinates
    world_points = []
    for point in contour:
        x, y = point[0]
        wx, wy = pixel_to_world(x, y, z_distance)
        world_points.append((wx, wy))

    # Calculate area using shoelace formula
    n = len(world_points)
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += world_points[i][0] * world_points[j][1]
        area -= world_points[j][0] * world_points[i][1]

    return abs(area) / 2.0


def calculate_oriented_bbox_dimensions_mm(contour, z_distance=camera_height):
    """
    Calculate oriented bounding box dimensions in real world coordinates
    contour: OpenCV contour
    z_distance: distance from camera in mm
    Returns: (width_mm, height_mm, angle, center_world, box_points_world)
    """
    if len(contour) < 5:  # minAreaRect needs at least 5 points
        return 0, 0, 0, (0, 0), []

    # Get oriented bounding rectangle
    rect = cv2.minAreaRect(contour)
    center, (width_px, height_px), angle = rect

    # Convert center to world coordinates
    center_world = pixel_to_world(center[0], center[1], z_distance)

    # Get box points in pixel coordinates
    box_points_px = cv2.boxPoints(rect)

    # Convert box points to world coordinates
    box_points_world = []
    for point in box_points_px:
        wx, wy = pixel_to_world(point[0], point[1], z_distance)
        box_points_world.append((wx, wy))

    # Calculate dimensions in world coordinates
    # Use two adjacent corners to calculate width and height
    p1, p2, p3, p4 = box_points_world

    # Calculate distances between adjacent corners
    width_mm = sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)
    height_mm = sqrt((p2[0] - p3[0]) ** 2 + (p2[1] - p3[1]) ** 2)

    # Convert box points back to integer pixel coordinates for drawing
    box_points_px_int = np.intp(box_points_px)

    return width_mm, height_mm, angle, center_world, box_points_px_int
