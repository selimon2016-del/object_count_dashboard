import streamlit as st
import numpy as np
import polars as pl
from typing import List, Optional, Tuple, Dict, Any
import cv2
import os
import sys
from src.measure.area_calculation import *
from src.measure.pixel_to_world import *


class AnnotatedFrameRenderer:
    """Component for drawing FastSAM annotations on frames."""
    
    def __init__(self, fastsam_df: Optional[pl.DataFrame] = None):
        self.fastsam_df = fastsam_df
        self.colors = self._generate_colors(20)  # Generate colors for base 20 (0-19)
        self.measurements_cache = {}  # Cache measurements per frame/track_id
    
    def _generate_colors(self, n_colors: int) -> List[Tuple[int, int, int]]:
        """Generate distinct colors for track visualization."""
        colors = []
        for i in range(n_colors):
            # Generate colors using HSV for better distinction
            hue = (i * 137.5) % 360  # Golden angle approximation
            saturation = 0.8
            value = 0.9
            
            # Convert HSV to RGB
            h = hue / 360.0
            s = saturation
            v = value
            
            c = v * s
            x = c * (1 - abs((h * 6) % 2 - 1))
            m = v - c
            
            if h < 1/6:
                r, g, b = c, x, 0
            elif h < 2/6:
                r, g, b = x, c, 0
            elif h < 3/6:
                r, g, b = 0, c, x
            elif h < 4/6:
                r, g, b = 0, x, c
            elif h < 5/6:
                r, g, b = x, 0, c
            else:
                r, g, b = c, 0, x
            
            r = int((r + m) * 255)
            g = int((g + m) * 255)
            b = int((b + m) * 255)
            
            colors.append((r, g, b))
        
        return colors
    
    def get_track_color(self, track_id: int) -> Tuple[int, int, int]:
        """Get color for a specific track ID using base 20."""
        color_idx = track_id % 20  # Base 20 system
        return self.colors[color_idx]
    
    def adjust_box_coordinates(self, box: List[float], crop_box_data: dict, original_height: int, original_width: int) -> List[float]:
        """Adjust bounding box coordinates from cropped space to original image space."""
        if not crop_box_data:
            return box
        
        # Get crop parameters (percentages)
        left_pct = crop_box_data.get("left", 0)
        top_pct = crop_box_data.get("top", 0)
        
        # Convert percentages to pixel values
        left_pixels = int(left_pct * original_width)
        top_pixels = int(top_pct * original_height)
        
        # Adjust coordinates to original image space
        x1, y1, x2, y2 = box
        adjusted_box = [
            x1 + left_pixels,  # x1
            y1 + top_pixels,   # y1
            x2 + left_pixels,  # x2
            y2 + top_pixels    # y2
        ]
        
        return adjusted_box

    def adjust_mask_coordinates(self, mask: List[List[float]], crop_box_data: dict, original_height: int, original_width: int) -> List[List[float]]:
        """Adjust mask coordinates from cropped space to original image space."""
        if not crop_box_data:
            return mask
        
        # Get crop parameters (percentages)
        left_pct = crop_box_data.get("left", 0)
        top_pct = crop_box_data.get("top", 0)
        
        # Convert percentages to pixel values (same as bounding boxes)
        left_pixels = int(left_pct * original_width)
        top_pixels = int(top_pct * original_height)
        
        # Adjust all points in the mask (same approach as bounding boxes)
        adjusted_mask = []
        for point in mask:
            if len(point) >= 2:
                # Add the crop offset (no scaling, just like bounding boxes)
                adjusted_point = [point[0] + left_pixels, point[1] + top_pixels]
                adjusted_mask.append(adjusted_point)
        
        return adjusted_mask

    def calculate_measurements_from_contour(self, contour: np.ndarray, track_id: int, frame_name: str) -> Tuple[Dict[str, float], Optional[np.ndarray]]:
        """Calculate measurements from contour and cache them. Returns measurements and oriented box points."""
        cache_key = f"{frame_name}_{track_id}"
        
        if cache_key in self.measurements_cache:
            return self.measurements_cache[cache_key]
        
        try:
            # Calculate oriented bounding box dimensions
            oriented_width_mm, oriented_height_mm, angle, center_world, box_points = calculate_oriented_bbox_dimensions_mm(contour, camera_height)
            
            # Calculate area
            oriented_bbox_area_mm2 = oriented_width_mm * oriented_height_mm
            longest_side = max(oriented_width_mm, oriented_height_mm)
            
            measurements = {
                'area_mm2': oriented_bbox_area_mm2,
                'max_length_mm': longest_side,
                'width_mm': oriented_width_mm,
                'height_mm': oriented_height_mm,
                'angle': angle
            }
            
            # Cache both measurements and box points
            result = (measurements, box_points)
            self.measurements_cache[cache_key] = result
            
            return result
            
        except Exception as e:
            print(f"Error calculating measurements for track {track_id}: {e}")
            return ({'area_mm2': 0, 'max_length_mm': 0, 'width_mm': 0, 'height_mm': 0, 'angle': 0}, None)

    def draw_measurement_text(self, image: np.ndarray, text: str, position: Tuple[int, int], 
                            color: Tuple[int, int, int], font_scale: float = 0.4, thickness: int = 1) -> np.ndarray:
        """Draw measurement text with background for better readability."""
        x, y = position
        
        # Calculate text size
        (text_width, text_height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        
        # Draw semi-transparent background rectangle
        overlay = image.copy()
        cv2.rectangle(overlay, (x - 2, y - text_height - 2), (x + text_width + 2, y + baseline + 2), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, image, 0.3, 0, image)
        
        # Draw white text
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)
        
        return image

    def draw_oriented_bounding_box(self, image: np.ndarray, box_points: np.ndarray, color: Tuple[int, int, int]) -> np.ndarray:
        """Draw oriented bounding box from 4 corner points."""
        if box_points is None or len(box_points) != 4:
            return image
        
        # Convert to integer coordinates
        points = box_points.astype(np.int32)
        
        # Check if points are within reasonable bounds
        h, w = image.shape[:2]
        valid_points = []
        for point in points:
            x, y = point
            # Allow some margin outside image bounds for partially visible boxes
            if -w <= x <= 2*w and -h <= y <= 2*h:
                valid_points.append(point)
        
        if len(valid_points) < 4:
            return image
        
        # Draw oriented bounding box outline with dashed style
        points = np.array(valid_points)
        
        # Draw dashed lines by drawing line segments
        overlay = image.copy()
        dash_length = 10
        
        for i in range(4):
            pt1 = points[i]
            pt2 = points[(i + 1) % 4]
            
            # Calculate line vector and length
            line_vec = pt2 - pt1
            line_length = np.linalg.norm(line_vec)
            
            if line_length > 0:
                # Normalize line vector
                line_unit = line_vec / line_length
                
                # Draw dashed line
                current_pos = 0
                while current_pos < line_length:
                    dash_start = pt1 + (current_pos * line_unit).astype(int)
                    dash_end = pt1 + (min(current_pos + dash_length, line_length) * line_unit).astype(int)
                    
                    cv2.line(overlay, tuple(dash_start), tuple(dash_end), color, 2)
                    current_pos += dash_length * 2  # Skip gap
        
        # Apply transparency
        cv2.addWeighted(overlay, 0.6, image, 0.4, 0, image)
        
        return image

    def draw_bounding_box(self, image: np.ndarray, box: List[float], track_id: int, score: float, 
                        measurements: Optional[Dict[str, float]] = None, 
                        oriented_box_points: Optional[np.ndarray] = None) -> np.ndarray:
        """Draw both axis-aligned and oriented bounding boxes with measurements."""
        x1, y1, x2, y2 = box
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        
        # Ensure coordinates are within image bounds
        h, w = image.shape[:2]
        x1 = max(0, min(x1, w-1))
        y1 = max(0, min(y1, h-1))
        x2 = max(0, min(x2, w-1))
        y2 = max(0, min(y2, h-1))
        
        # Skip if box is invalid
        if x1 >= x2 or y1 >= y2:
            return image
        
        # Get color for this track
        color = self.get_track_color(track_id)
        
        # Draw axis-aligned bounding box outline (solid line)
        overlay = image.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        cv2.addWeighted(overlay, 0.7, image, 0.3, 0, image)
        
        # Draw oriented bounding box if available (dashed line, slightly different color)
        if oriented_box_points is not None:
            # Ensure oriented box points are within image bounds
            oriented_box_in_bounds = []
            for point in oriented_box_points:
                x, y = point
                if 0 <= x < w and 0 <= y < h:
                    oriented_box_in_bounds.append(point)
            
            if len(oriented_box_in_bounds) >= 4:
                oriented_box_array = np.array(oriented_box_in_bounds)
                # Use a slightly lighter version of the color for oriented box
                oriented_color = tuple(min(255, int(c * 1.2)) for c in color)
                image = self.draw_oriented_bounding_box(image, oriented_box_array, oriented_color)
        
        # Prepare text labels
        labels = [f"ID: {track_id}"]
        
        # Add measurements if available
        if measurements:
            area = measurements.get('area_mm2', 0)
            max_length = measurements.get('max_length_mm', 0)
            
            if area > 0:
                labels.append(f"Area: {area:.1f} mm²")
            if max_length > 0:
                labels.append(f"Length: {max_length:.1f} mm")
        
        # Calculate text positioning - ensure it's within image bounds
        font_scale = 0.4
        thickness = 1
        line_height = 15
        
        # Position text above the box, but ensure it doesn't go off the top of the image
        text_x = x1
        text_y = max(y1 - 5, line_height * len(labels) + 5)  # Ensure minimum distance from top
        
        # Draw each label
        for i, label in enumerate(labels):
            current_y = text_y - (i * line_height)
            # Ensure text doesn't go above the image
            if current_y >= 15:  # At least 15 pixels from top for visibility
                image = self.draw_measurement_text(image, label, (text_x, current_y), color, font_scale, thickness)
        
        return image
    
        
    def draw_oriented_bounding_box(self, image: np.ndarray, box_points: np.ndarray, color: Tuple[int, int, int]) -> np.ndarray:
        """Draw oriented bounding box from 4 corner points with proper coordinate validation."""
        if box_points is None or len(box_points) != 4:
            return image
        
        # Convert to integer coordinates
        points = box_points.astype(np.int32)
        
        # Check if points are within reasonable bounds
        h, w = image.shape[:2]
        valid_points = []
        for point in points:
            x, y = point
            # Allow some margin outside image bounds for partially visible boxes
            if -w <= x <= 2*w and -h <= y <= 2*h:
                valid_points.append(point)
        
        if len(valid_points) < 4:
            return image
        
        # Draw oriented bounding box outline with dashed style
        points = np.array(valid_points)
        
        # Draw dashed lines by drawing line segments
        overlay = image.copy()
        dash_length = 10
        
        for i in range(4):
            pt1 = points[i]
            pt2 = points[(i + 1) % 4]
            
            # Calculate line vector and length
            line_vec = pt2 - pt1
            line_length = np.linalg.norm(line_vec)
            
            if line_length > 0:
                # Normalize line vector
                line_unit = line_vec / line_length
                
                # Draw dashed line
                current_pos = 0
                while current_pos < line_length:
                    dash_start = pt1 + (current_pos * line_unit).astype(int)
                    dash_end = pt1 + (min(current_pos + dash_length, line_length) * line_unit).astype(int)
                    
                    # Check if dash points are within image bounds
                    if (0 <= dash_start[0] < w and 0 <= dash_start[1] < h and 
                        0 <= dash_end[0] < w and 0 <= dash_end[1] < h):
                        cv2.line(overlay, tuple(dash_start), tuple(dash_end), color, 2)
                    current_pos += dash_length * 2  # Skip gap
        
        # Apply transparency
        cv2.addWeighted(overlay, 0.6, image, 0.4, 0, image)
        
        return image
    
    def draw_mask(self, image: np.ndarray, mask: List[List[float]], track_id: int, frame_name: str) -> Tuple[np.ndarray, Optional[Dict[str, float]], Optional[np.ndarray]]:
        """Draw segmentation mask outline on image and return measurements and oriented box points."""
        if not mask or len(mask) == 0:
            return image, None, None
        
        measurements = None
        oriented_box_points = None
        
        # Convert mask to numpy array
        mask_array = np.array(mask, dtype=np.float32)
        
        # Check if this is coordinate points (shape: [n_points, 2]) or a 2D mask
        if len(mask_array.shape) == 2 and mask_array.shape[1] == 2:
            # This is a list of [x, y] coordinate points - draw them as a polygon
            points = mask_array.astype(np.int32)
            
            # Check if points are within image bounds
            h, w = image.shape[:2]
            valid_points = []
            for point in points:
                x, y = point
                if 0 <= x < w and 0 <= y < h:
                    valid_points.append(point)
            
            if len(valid_points) > 2:  # Need at least 3 points for a polygon
                valid_points = np.array(valid_points)
                # Get color for this track
                color = self.get_track_color(track_id)
                
                # Draw the polygon outline
                cv2.polylines(image, [valid_points], isClosed=True, color=color, thickness=2)
                
                # Calculate measurements from the polygon contour
                measurements, oriented_box_points = self.calculate_measurements_from_contour(valid_points, track_id, frame_name)
            
            return image, measurements, oriented_box_points
        
        # If mask is 2D (height x width), use it as a binary mask
        elif len(mask_array.shape) == 2:
            mask_binary = (mask_array > 0.5).astype(np.uint8)
            
            # Get color for this track
            color = self.get_track_color(track_id)
            
            # Find contours for outline
            contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                
                # Calculate measurements
                measurements, oriented_box_points = self.calculate_measurements_from_contour(largest_contour, track_id, frame_name)
                
                # Draw contour outline (consistent line width with boxes)
                cv2.drawContours(image, [largest_contour], -1, color, 2)
            
            return image, measurements, oriented_box_points
        
        else:
            # Unsupported format
            return image, None, None
    
    def get_frame_annotations(self, frame_name: str) -> List[Dict[str, Any]]:
        """Get all annotations for a specific frame."""
        if self.fastsam_df is None or len(self.fastsam_df) == 0:
            return []
        
        # Filter dataframe for this frame
        frame_data = self.fastsam_df.filter(pl.col("frame_name") == frame_name)
        
        if len(frame_data) == 0:
            return []
        
        # Convert to list of dictionaries
        annotations = []
        for row in frame_data.iter_rows(named=True):
            annotations.append({
                "track_id": row["track_id"],
                "box": row["box"],
                "mask": row["mask"],
                "score": row["score"]
            })
        
        return annotations
    
    def draw_annotated_frame(self, image: np.ndarray, frame_name: str, show_boxes: bool = True, 
                           show_masks: bool = True, crop_box_data: dict = None) -> np.ndarray:
        """Draw all annotations on a frame efficiently with measurements and both box types."""
        if self.fastsam_df is None or len(self.fastsam_df) == 0:
            return image
        
        # Get annotations for this frame
        annotations = self.get_frame_annotations(frame_name)
        
        if not annotations:
            return image
        
        # Create a copy to avoid modifying original
        annotated_image = image.copy()
        
        # Dictionary to store measurements and oriented box points for each track_id
        track_measurements = {}
        track_oriented_boxes = {}
        
        # Draw masks first and collect measurements
        if show_masks:
            for annotation in annotations:
                if annotation["mask"] is not None:
                    # Adjust mask coordinates if crop data is available
                    mask = annotation["mask"]
                    if crop_box_data:
                        mask = self.adjust_mask_coordinates(mask, crop_box_data, image.shape[0], image.shape[1])
                    
                    annotated_image, measurements, oriented_box_points = self.draw_mask(
                        annotated_image, 
                        mask, 
                        annotation["track_id"],
                        frame_name
                    )
                    
                    if measurements:
                        track_measurements[annotation["track_id"]] = measurements
                    if oriented_box_points is not None:
                        track_oriented_boxes[annotation["track_id"]] = oriented_box_points
        
        # Draw bounding boxes with measurements and oriented boxes
        if show_boxes:
            for annotation in annotations:
                if annotation["box"] is not None:
                    # Adjust box coordinates if crop data is available
                    box = annotation["box"]
                    if crop_box_data:
                        box = self.adjust_box_coordinates(box, crop_box_data, image.shape[0], image.shape[1])
                    
                    # Get measurements and oriented box points for this track (if available)
                    measurements = track_measurements.get(annotation["track_id"])
                    oriented_box_points = track_oriented_boxes.get(annotation["track_id"])
                    
                    annotated_image = self.draw_bounding_box(
                        annotated_image,
                        box,
                        annotation["track_id"],
                        annotation["score"],
                        measurements,
                        oriented_box_points
                    )
        
        return annotated_image
    
    def render_annotation_controls(self) -> Dict[str, Any]:
        """Render controls for annotation display."""
        st.markdown("#### Annotation Controls")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            show_boxes = st.checkbox("Show Bounding Boxes", value=True, key="show_boxes")
        
        with col2:
            show_masks = st.checkbox("Show Masks", value=True, key="show_masks")
        
        with col3:
            mask_alpha = st.slider("Mask Opacity", 0.0, 1.0, 0.3, 0.1, key="mask_alpha")
        
        return {
            "show_boxes": show_boxes,
            "show_masks": show_masks,
            "mask_alpha": mask_alpha
        }
    
    def render_annotation_stats(self, frame_name: str) -> None:
        """Render statistics for current frame annotations including measurements."""
        annotations = self.get_frame_annotations(frame_name)
        
        if not annotations:
            st.info("No annotations found for this frame")
            return
        
        # Calculate measurement statistics
        all_measurements = []
        for annotation in annotations:
            cache_key = f"{frame_name}_{annotation['track_id']}"
            if cache_key in self.measurements_cache:
                measurements_data, _ = self.measurements_cache[cache_key]  # Unpack tuple
                all_measurements.append(measurements_data)
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Objects in Frame", len(annotations))
        
        with col2:
            if annotations:
                avg_score = np.mean([ann["score"] for ann in annotations])
                st.metric("Average Score", f"{avg_score:.3f}")
            else:
                st.metric("Average Score", "N/A")
        
        with col3:
            if all_measurements:
                avg_area = np.mean([m["area_mm2"] for m in all_measurements])
                st.metric("Avg Area", f"{avg_area:.1f} mm²")
            else:
                st.metric("Avg Area", "N/A")
        
        with col4:
            if all_measurements:
                avg_length = np.mean([m["max_length_mm"] for m in all_measurements])
                st.metric("Avg Max Length", f"{avg_length:.1f} mm")
            else:
                st.metric("Avg Max Length", "N/A")


def create_annotated_frame_renderer(fastsam_df: Optional[pl.DataFrame] = None) -> AnnotatedFrameRenderer:
    """Create an annotated frame renderer instance."""
    return AnnotatedFrameRenderer(fastsam_df)


def render_annotated_frame_interface(image: np.ndarray, frame_name: str, 
                                   fastsam_df: Optional[pl.DataFrame] = None) -> np.ndarray:
    """Render the complete annotated frame interface."""
    if fastsam_df is None or len(fastsam_df) == 0:
        st.warning("No FastSAM data available for annotations")
        return image
    
    # Create renderer
    renderer = create_annotated_frame_renderer(fastsam_df)
    
    # Draw annotated frame (always show both boxes and masks)
    annotated_image = renderer.draw_annotated_frame(
        image, 
        frame_name,
        show_boxes=True,
        show_masks=True
    )
    
    return annotated_image


def render_annotated_frame_with_controls(image: np.ndarray, frame_name: str, 
                                       fastsam_df: Optional[pl.DataFrame] = None) -> np.ndarray:
    """Render annotated frame with user controls for boxes and masks."""
    if fastsam_df is None or len(fastsam_df) == 0:
        st.warning("No FastSAM data available for annotations")
        return image
    
    # Create renderer
    renderer = create_annotated_frame_renderer(fastsam_df)
    
    # Render controls
    col1, col2 = st.columns(2)
    with col1:
        show_boxes = st.checkbox("Show Bounding Boxes", value=True, key="show_boxes")
    with col2:
        show_masks = st.checkbox("Show Masks", value=True, key="show_masks")
    
    # Draw annotated frame based on selections
    annotated_image = renderer.draw_annotated_frame(
        image, 
        frame_name,
        show_boxes=show_boxes,
        show_masks=show_masks
    )
    
    return annotated_image