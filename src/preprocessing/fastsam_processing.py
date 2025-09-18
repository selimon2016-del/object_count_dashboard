"""
FastSAM Processing

First, FastSAM runs all of the processing.
    Saves all of the results to a polars dataframe (and then to disk on parquet).
    Schema:
    * frame_name
    * track_id
    * box
    * mask
    * score
Saved to `PROJECT/datasets/FastSAM/fastsam_raw_results.parquet`

Then, the separate instances of track_id are combined to a single instance.
* track_id (should be unique across all frames)
* length
* area
* score
Saved to `PROJECT/datasets/FastSAM/tracked_objects.parquet`

Both dataframes are needed.
"""

from ultralytics import YOLO
import polars as pl
import time
import logging
from alizarin_utils import FileManager


fastsam_params = {
    "model": "FastSAM-s.pt",
    "conf": 0.05,
    "iou": 0.5,
    "image_size": 220,  # 640
    "tracker": "bytetrack.yaml",
    "verbose": False,
    "image_crop": {"left": 0.15, "right": 0.15, "top": 0.0, "bottom": 0.3},
}


# Set up logging
def setup_debug_logging():
    """Set up debug logging with file handler."""
    logger = logging.getLogger(__name__)

    # Create file handler
    file_handler = logging.FileHandler("fastsam_debug.log")
    file_handler.setLevel(logging.DEBUG)

    # Create console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    # Create formatter
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    # Add handlers to logger
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    logger.setLevel(logging.DEBUG)

    return logger


# Initialize logger
logger = setup_debug_logging()


def crop_image(img):
    """Crops image cutting inward from a percentage of the length/width of the image."""

    height, width = img.shape[:2]
    logger.debug(f"Original image shape: {img.shape}")

    # Calculate crop boundaries
    left_crop = int(width * fastsam_params["image_crop"]["left"])
    right_crop = int(width * (1 - fastsam_params["image_crop"]["right"]))
    top_crop = int(height * fastsam_params["image_crop"]["top"])
    bottom_crop = int(height * (1 - fastsam_params["image_crop"]["bottom"]))

    logger.debug(
        f"Crop boundaries - left: {left_crop}, right: {right_crop}, top: {top_crop}, bottom: {bottom_crop}"
    )

    cropped = img[top_crop:bottom_crop, left_crop:right_crop]
    logger.debug(f"Cropped image shape: {cropped.shape}")

    return cropped


def create_fastsam_model():
    logger.info(f"Creating FastSAM model: {fastsam_params['model']}")
    try:
        model = YOLO(fastsam_params["model"])
        logger.info("FastSAM model created successfully")
        return model
    except Exception as e:
        logger.error(f"Failed to create FastSAM model: {e}")
        raise


def track_with_segmentation(img_list, model):
    logger.debug(f"Tracking with segmentation on {len(img_list)} images")
    logger.debug(
        f"FastSAM parameters: conf={fastsam_params['conf']}, iou={fastsam_params['iou']}, image_size={fastsam_params['image_size']}"
    )

    try:
        # Use track with segmentation to get both boxes, masks, and tracking IDs for all images
        results = model.track(
            img_list,
            conf=fastsam_params["conf"],
            iou=fastsam_params["iou"],
            imgsz=fastsam_params["image_size"],
            tracker=fastsam_params["tracker"],
            verbose=fastsam_params["verbose"],
            save=False,
            show=False,
        )

        if not results or len(results) == 0:
            raise Exception("No results returned from FastSAM tracking")

        logger.debug(f"Tracking completed. Found {len(results)} result objects")
        for i, result in enumerate(results):
            logger.debug(
                f"Result {i}: Found {len(result.boxes) if hasattr(result, 'boxes') and result.boxes is not None else 0} objects"
            )
            logger.debug(
                f"Result {i}: Masks available: {hasattr(result, 'masks') and result.masks is not None}"
            )
            if (
                hasattr(result, "boxes")
                and result.boxes is not None
                and hasattr(result.boxes, "id")
            ):
                track_ids = (
                    result.boxes.id.cpu().numpy() if result.boxes.id is not None else []
                )
                logger.debug(f"Result {i}: Track IDs: {track_ids}")
        return results
    except Exception as e:
        error_msg = f"Error during FastSAM tracking: {e}"
        logger.error(error_msg)
        raise Exception(error_msg)


def convert_result_to_dict(frame_name: str, result):
    """
    Convert a FastSAM result to a list of dictionaries, one per detected object.
    Including:
    * frame_name
    * track_id (from FastSAM tracking system)
    * box
    * mask
    * score
    """
    logger.debug(f"Converting result for frame: {frame_name}")

    dict_results = []

    if not hasattr(result, "boxes") or result.boxes is None:
        logger.warning(f"No boxes found in result for frame: {frame_name}")
        return dict_results

    logger.debug(f"Processing {len(result.boxes)} detections for frame: {frame_name}")

    # Check if masks are available in the result
    has_masks = hasattr(result, "masks") and result.masks is not None
    logger.debug(f"Masks available: {has_masks}")

    # Get boxes data and convert to Python lists immediately
    boxes_data = []
    conf_data = []
    track_ids = []
    if hasattr(result.boxes, "xyxy") and result.boxes.xyxy is not None:
        boxes_tensor = result.boxes.xyxy.cpu()
        boxes_data = [box.tolist() for box in boxes_tensor]
    if hasattr(result.boxes, "conf") and result.boxes.conf is not None:
        conf_tensor = result.boxes.conf.cpu()
        conf_data = [float(conf.item()) for conf in conf_tensor]
    if hasattr(result.boxes, "id") and result.boxes.id is not None:
        id_tensor = result.boxes.id.cpu()
        track_ids = [int(track_id.item()) for track_id in id_tensor]

    # Get masks data if available and convert to Python lists immediately
    masks_data = None
    if has_masks and hasattr(result.masks, "data") and result.masks.data is not None:
        try:
            masks_tensor = result.masks.data.cpu()
            masks_data = [mask.tolist() for mask in masks_tensor]
            logger.debug(f"Masks data shape: {len(masks_data)} masks")
        except Exception as e:
            logger.warning(f"Could not extract masks data: {e}")
            masks_data = None

    for i in range(len(boxes_data)):
        try:
            # Use track ID from FastSAM tracking system, or generate one if not available
            if i < len(track_ids) and track_ids[i] is not None:
                track_id = int(track_ids[i])  # Ensure it's a plain integer
            else:
                # Generate a simple sequential ID if tracking failed
                track_id = i + 1
            # Box coordinates are already Python lists
            box_coords = boxes_data[i]
            # Score is already a Python float
            score = conf_data[i] if i < len(conf_data) else 0.0

            # Get mask if available and convert to contour points
            mask_data = None
            if masks_data is not None and i < len(masks_data):
                # Convert 2D mask to contour points
                mask_tensor = masks_data[i]
                if isinstance(mask_tensor, list) and len(mask_tensor) > 0:
                    # Convert to numpy array for processing
                    import numpy as np
                    import cv2

                    mask_array = np.array(mask_tensor, dtype=np.float32)

                    # Create binary mask
                    mask_binary = (mask_array > 0.5).astype(np.uint8)

                    # Find contours
                    contours, _ = cv2.findContours(
                        mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                    )

                    if contours:
                        # Get the largest contour
                        largest_contour = max(contours, key=cv2.contourArea)
                        # Convert to list of [x, y] points
                        mask_data = [
                            [int(point[0][0]), int(point[0][1])]
                            for point in largest_contour
                        ]
                        logger.debug(
                            f"Mask {i} converted to {len(mask_data)} contour points"
                        )
                    else:
                        logger.debug(f"No contours found for mask {i}")
                        mask_data = None
                else:
                    logger.debug(f"Invalid mask data for detection {i}")
                    mask_data = None
            else:
                logger.debug(f"No mask available for detection {i}")

            logger.debug(
                f"Detection {i}: id={track_id}, score={score:.3f}, box={box_coords}, has_mask={mask_data is not None}"
            )

            dict_results.append(
                {
                    "frame_name": frame_name,
                    "track_id": track_id,
                    "box": box_coords,
                    "mask": mask_data,
                    "score": score,
                }
            )
        except Exception as e:
            logger.error(f"Error processing detection {i} for frame {frame_name}: {e}")
            continue

    logger.debug(f"Converted {len(dict_results)} detections for frame: {frame_name}")
    return dict_results


def process_all_frames_batch(images, model, frame_names):
    logger.info(f"Processing {len(images)} frames in batch for tracking")

    try:
        # Crop all images before processing
        cropped_images = [crop_image(img) for img in images]

        # Process all images at once for consistent tracking
        results = track_with_segmentation(cropped_images, model)

        # Convert results for each frame
        all_dict_results = []
        for i, (result, frame_name) in enumerate(zip(results, frame_names)):
            dict_results = convert_result_to_dict(frame_name, result)
            all_dict_results.extend(dict_results)
            logger.info(
                f"Frame {frame_name} processed successfully. Found {len(dict_results)} objects."
            )

        logger.info(
            f"Batch processing complete. Total objects found: {len(all_dict_results)}"
        )
        return all_dict_results
    except Exception as e:
        error_msg = f"Error processing frames in batch: {e}"
        logger.error(error_msg)
        # Re-raise the exception so the calling function can handle it
        raise Exception(error_msg)


# Deprecated function removed - use fastsam_process_rgb_images_with_progress instead


def fastsam_process_rgb_images_with_progress(
    fm: FileManager, dataset_category: str, dataset: str, progress_callback=None
):
    """
    Use FastSAM to process RGB images in a dataset with progress tracking.
    Results saved to `PROJECT/datasets/FastSAM/fastsam_raw_results.parquet`
    """
    logger.info(
        f"Starting FastSAM processing for dataset: {dataset_category}/{dataset}"
    )

    if not fm or not dataset_category or not dataset:
        logger.error(
            "Invalid parameters provided to fastsam_process_rgb_images_with_progress"
        )
        return False

    try:
        # Get RGB images folder path
        rgb_folder_path = f"{dataset_category}/{dataset}/rgb_images"
        logger.info(f"RGB folder path: {rgb_folder_path}")

        # Check if RGB folder exists by trying to list its contents
        try:
            test_list = fm.list_folder_contents(rgb_folder_path)
            if test_list is None:
                logger.error(f"RGB folder does not exist: {rgb_folder_path}")
                print(f"RGB folder does not exist: {rgb_folder_path}")
                return False
        except Exception as e:
            logger.error(
                f"RGB folder does not exist or is not accessible: {rgb_folder_path}. Error: {e}"
            )
            print(f"RGB folder does not exist or is not accessible: {rgb_folder_path}")
            return False

        # Load RGB images
        image_filenames = fm.list_folder_contents(rgb_folder_path)
        logger.info(
            f"Found {len(image_filenames) if image_filenames else 0} RGB images"
        )

        if not image_filenames:
            logger.warning("No RGB images found to process")
            print("No RGB images found to process")
            return False

        # Create polars df
        fastsam_track_df = pl.DataFrame()
        logger.info("Created empty polars DataFrame for results")

        # Create model
        logger.info("Creating FastSAM model...")
        try:
            model = create_fastsam_model()
        except Exception as e:
            error_msg = f"Failed to create FastSAM model: {e}"
            logger.error(error_msg)
            print(f"ERROR: {error_msg}")
            if progress_callback:
                progress_callback(0, 0, 0, "Model Creation Failed", 0, error_msg)
            return False

        total_images = len(image_filenames)
        start_time = time.time()
        logger.info(f"Starting processing of {total_images} images")

        # Load all images first
        logger.info("Loading all images for batch processing...")
        images = []
        valid_filenames = []

        for i, image_filename in enumerate(image_filenames):
            logger.debug(f"Loading image {i + 1}/{total_images}: {image_filename}")

            # Calculate progress for loading phase
            progress = (i + 1) / (
                total_images * 2
            )  # Half progress for loading, half for processing

            # Call progress callback if provided (for UI updates)
            if progress_callback:
                should_continue = progress_callback(
                    progress, i + 1, total_images, f"Loading {image_filename}", 0
                )
                if not should_continue:
                    logger.info("FastSAM processing stopped by user")
                    print("FastSAM processing stopped by user")
                    return False

            try:
                img = fm.read_image(f"{rgb_folder_path}/{image_filename}")
                if img is None:
                    error_msg = f"Failed to read image: {image_filename}"
                    logger.error(error_msg)
                    print(f"ERROR: {error_msg}")
                    if progress_callback:
                        progress_callback(
                            progress,
                            i + 1,
                            total_images,
                            f"Loading {image_filename}",
                            0,
                            error_msg,
                        )
                    return False

                images.append(img)
                valid_filenames.append(image_filename)
            except Exception as e:
                error_msg = f"Critical error loading image {image_filename}: {e}"
                logger.error(error_msg)
                print(f"ERROR: {error_msg}")
                if progress_callback:
                    progress_callback(
                        progress,
                        i + 1,
                        total_images,
                        f"Loading {image_filename}",
                        0,
                        error_msg,
                    )
                return False

        # Process all images in batch for consistent tracking
        logger.info(f"Processing {len(images)} images in batch for tracking...")

        # Update progress for batch processing phase
        if progress_callback:
            should_continue = progress_callback(
                0.5, len(images), len(images), "Processing images in batch...", 0
            )
            if not should_continue:
                logger.info("FastSAM processing stopped by user")
                print("FastSAM processing stopped by user")
                return False

        try:
            dict_results = process_all_frames_batch(images, model, valid_filenames)
            if dict_results:  # Only add if there are results
                fastsam_track_df = pl.concat(
                    [fastsam_track_df, pl.DataFrame(dict_results)]
                )
                logger.debug(f"Added {len(dict_results)} objects to results DataFrame")
            else:
                logger.debug("No objects found in any images")

            # Update progress to show processing complete
            if progress_callback:
                progress_callback(
                    0.9,
                    len(images),
                    len(images),
                    "Processing complete, saving results...",
                    0,
                )
        except Exception as e:
            error_msg = f"Critical error during batch processing: {e}"
            logger.error(error_msg)
            print(f"ERROR: {error_msg}")
            if progress_callback:
                progress_callback(
                    0.5,
                    len(images),
                    len(images),
                    "Batch Processing Failed",
                    0,
                    error_msg,
                )
            return False

        # Save results only if DataFrame is not empty
        if len(fastsam_track_df) > 0:
            parquet_path = f"{dataset_category}/{dataset}/datasets/FastSAM/fastsam_raw_results.parquet"
            logger.info(f"Saving results to {parquet_path}")
            logger.info(f"Total objects detected: {len(fastsam_track_df)}")
            fm.write_parquet(fastsam_track_df, parquet_path)

            # Save crop box information
            crop_box_path = (
                f"{dataset_category}/{dataset}/datasets/FastSAM/crop_box.json"
            )

            crop_box_data = {
                "left": fastsam_params["image_crop"]["left"],
                "right": fastsam_params["image_crop"]["right"],
                "top": fastsam_params["image_crop"]["top"],
                "bottom": fastsam_params["image_crop"]["bottom"],
                "imsz": fastsam_params["image_size"],  # Add original image size
            }
            fm.write_json(crop_box_data, crop_box_path)
            logger.info(f"Saved crop box data to {crop_box_path}")

            # Final status
            total_time = time.time() - start_time
            logger.info(
                f"FastSAM processing complete! Processed {total_images} RGB images in {total_time:.1f} seconds"
            )
            print(
                f"FastSAM processing complete! Processed {total_images} RGB images in {total_time:.1f} seconds"
            )
            return True
        else:
            logger.warning(
                "No objects detected in any images. Not saving empty results file."
            )
            print("No objects detected in any images. Not saving empty results file.")

            # Final status
            total_time = time.time() - start_time
            logger.info(
                f"FastSAM processing complete! Processed {total_images} RGB images in {total_time:.1f} seconds (no objects detected)"
            )
            print(
                f"FastSAM processing complete! Processed {total_images} RGB images in {total_time:.1f} seconds (no objects detected)"
            )
            return False

    except Exception as e:
        error_msg = f"Critical error during FastSAM processing: {e}"
        logger.error(error_msg)
        print(f"ERROR: {error_msg}")
        if progress_callback:
            progress_callback(0, 0, 0, "Processing Failed", 0, error_msg)
        return False
