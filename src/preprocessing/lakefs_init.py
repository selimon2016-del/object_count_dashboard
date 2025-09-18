from alizarin_utils import FileManager, BayerImage
import time

BASE_DIRECTORY = "lakefs://barbin-data/main/bingo/woodbelt/"


def init_lake_fs():
    """Initializes the LakeFS file manager in the BASE_DIRECTORY."""

    fm = FileManager(project_location="lakefs", project_path=BASE_DIRECTORY)

    return fm


def get_dataset_categories(fm: FileManager):
    """Returns the dataset categories (parent folders, e.g. manual captures, or daily captures)"""

    return fm.list_folder_contents("")


def get_datasets_for_category(fm: FileManager, dataset_category: str):
    """Returns the datasets (time folders, e.g. 2025-01-01, 2025-01-02, etc.)"""

    return fm.list_folder_contents(dataset_category)


def check_folder_status(fm: FileManager, dataset_category: str, dataset: str) -> dict:
    """Check the status of all three image folders for a given dataset."""
    if not fm or not dataset_category or not dataset:
        return {
            "raw_exists": False,
            "rgb_exists": False,
            "dop_exists": False,
            "raw_count": 0,
            "rgb_count": 0,
            "dop_count": 0,
            "needs_processing": False,
        }

    try:
        # Check raw images
        try:
            raw_images = fm.list_folder_contents(
                f"{dataset_category}/{dataset}/raw_images"
            )
            raw_count = len(raw_images) if raw_images else 0
            raw_exists = raw_count > 0
        except Exception:
            raw_images = []
            raw_count = 0
            raw_exists = False

        # Check rgb images
        try:
            rgb_images = fm.list_folder_contents(
                f"{dataset_category}/{dataset}/rgb_images"
            )
            rgb_count = len(rgb_images) if rgb_images else 0
            rgb_exists = rgb_count > 0
        except Exception:
            rgb_images = []
            rgb_count = 0
            rgb_exists = False

        # Check dop images
        try:
            dop_images = fm.list_folder_contents(
                f"{dataset_category}/{dataset}/dop_images"
            )
            dop_count = len(dop_images) if dop_images else 0
            dop_exists = dop_count > 0
        except Exception:
            dop_images = []
            dop_count = 0
            dop_exists = False

        # Determine if processing is needed
        needs_processing = raw_exists and (
            not rgb_exists
            or not dop_exists
            or rgb_count != raw_count
            or dop_count != raw_count
        )

        return {
            "raw_exists": raw_exists,
            "rgb_exists": rgb_exists,
            "dop_exists": dop_exists,
            "raw_count": raw_count,
            "rgb_count": rgb_count,
            "dop_count": dop_count,
            "needs_processing": needs_processing,
        }
    except Exception as e:
        print(f"Error checking folder status: {e}")
        return {
            "raw_exists": False,
            "rgb_exists": False,
            "dop_exists": False,
            "raw_count": 0,
            "rgb_count": 0,
            "dop_count": 0,
            "needs_processing": False,
        }


def _get_raw_images(fm: FileManager, dataset_category: str, dataset: str) -> list:
    """Get list of raw images to process."""
    try:
        raw_images = fm.list_folder_contents(f"{dataset_category}/{dataset}/raw_images")
        if not raw_images:
            print("No raw images found to process")
            return []
        return raw_images
    except Exception as e:
        print(f"Error accessing raw images folder: {e}")
        return []


def _calculate_progress_info(i: int, total_images: int, start_time: float) -> tuple:
    """Calculate progress and remaining time."""
    progress = (i + 1) / total_images
    elapsed_time = time.time() - start_time

    estimated_remaining_time = 0
    if i > 0:  # Avoid division by zero
        avg_time_per_image = elapsed_time / i
        remaining_images = total_images - i
        estimated_remaining_time = avg_time_per_image * remaining_images

    return progress, estimated_remaining_time


def _process_single_image(
    fm: FileManager, dataset_category: str, dataset: str, img_filename: str
) -> bool:
    """Process a single image (RGB and DOP)."""
    try:
        img = fm.read_image(f"{dataset_category}/{dataset}/raw_images/{img_filename}")

        # Check if image is valid
        if img is None or img.size == 0:
            print(f"Skipping {img_filename}: Invalid or empty image")
            return False

        # Create BayerImage
        try:
            bayer = BayerImage(img)
        except Exception as e:
            print(f"Error creating BayerImage for {img_filename}: {e}")
            return False

        # Process RGB and DOP
        rgb_success = _process_rgb_image(
            fm, dataset_category, dataset, img_filename, bayer
        )
        dop_success = _process_dop_image(
            fm, dataset_category, dataset, img_filename, bayer
        )

        return rgb_success and dop_success

    except Exception as e:
        print(f"Error processing {img_filename}: {e}")
        return False


def _process_rgb_image(
    fm: FileManager, dataset_category: str, dataset: str, img_filename: str, bayer
) -> bool:
    """Process RGB image."""
    if fm.file_exists(f"{dataset_category}/{dataset}/rgb_images/{img_filename}"):
        return True

    try:
        rgb = bayer.rgb

        if rgb is not None and rgb.size > 0:
            # RGB is already in the correct format, just ensure it's uint8
            if rgb.dtype != "uint8":
                rgb = rgb.astype("uint8")

            fm.write_image(
                rgb, f"{dataset_category}/{dataset}/rgb_images/{img_filename}"
            )
            return True
        else:
            print(f"Skipping RGB for {img_filename}: Invalid RGB data")
            return False
    except Exception as e:
        print(f"Error processing RGB for {img_filename}: {e}")
        return False


def _process_dop_image(
    fm: FileManager, dataset_category: str, dataset: str, img_filename: str, bayer
) -> bool:
    """Process DOP image."""
    if fm.file_exists(f"{dataset_category}/{dataset}/dop_images/{img_filename}"):
        return True

    try:
        dop = bayer.DOP

        if dop is not None and dop.size > 0:
            # Scale from 0-1 to 0-255 and convert to uint8
            if dop.max() <= 1.0:
                dop_scaled = (dop * 255).astype("uint8")
            else:
                dop_scaled = dop.astype("uint8")
            fm.write_image(
                dop_scaled, f"{dataset_category}/{dataset}/dop_images/{img_filename}"
            )
            return True
        else:
            print(f"Skipping DOP for {img_filename}: Invalid DOP data")
            return False
    except Exception as e:
        print(f"Error processing DOP for {img_filename}: {e}")
        return False


def check_fastsam_parquet_exists(
    fm: FileManager, dataset_category: str, dataset: str
) -> bool:
    """Check if the FastSAM results Parquet file exists."""
    try:
        parquet_path = (
            f"{dataset_category}/{dataset}/datasets/FastSAM/fastsam_raw_results.parquet"
        )
        return fm.file_exists(parquet_path)
    except Exception:
        return False


def process_images_with_progress(
    fm: FileManager, dataset_category: str, dataset: str, progress_callback=None
) -> bool:
    """Process images with optional progress callback for UI updates."""
    if not fm or not dataset_category or not dataset:
        return False

    try:
        # Get raw images to process
        raw_images = _get_raw_images(fm, dataset_category, dataset)
        if not raw_images:
            return False

        total_images = len(raw_images)
        start_time = time.time()

        for i, img_filename in enumerate(raw_images):
            # Calculate progress and remaining time
            progress, estimated_remaining_time = _calculate_progress_info(
                i, total_images, start_time
            )

            # Call progress callback if provided (for UI updates)
            if progress_callback:
                should_continue = progress_callback(
                    progress,
                    i + 1,
                    total_images,
                    img_filename,
                    estimated_remaining_time,
                )
                if not should_continue:
                    print("Processing stopped by user")
                    return False

            # Process the single image
            _process_single_image(fm, dataset_category, dataset, img_filename)

        # Final status
        total_time = time.time() - start_time
        print(
            f"Processing complete! Processed {total_images} images in {total_time:.1f} seconds"
        )

        return True

    except Exception as e:
        print(f"Error during image processing: {e}")
        return False
