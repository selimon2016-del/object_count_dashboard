import streamlit as st
import numpy as np
import polars as pl
from typing import List, Optional
from src.gui_components.sidebar import render_sidebar
from src.gui_components.visualization.video_player import render_video_player_interface, render_annotated_video_player_interface
from src.gui_components.visualization.histograms import render_histogram_interface
from src.preprocessing.lakefs_init import init_lake_fs


@st.cache_data
def load_fastsam_data(_fm, dataset_category: str, dataset: str) -> Optional[pl.DataFrame]:
    """Load FastSAM results from parquet file."""
    try:
        parquet_path = f"{dataset_category}/{dataset}/datasets/FastSAM/fastsam_raw_results.parquet"
        df = _fm.read_parquet(parquet_path)
        return df
    except Exception as e:
        st.error(f"Error loading FastSAM data: {e}")
        return None


@st.cache_data
def load_tracked_objects_data(_fm, dataset_category: str, dataset: str) -> Optional[pl.DataFrame]:
    """Load tracked objects data from parquet file."""
    try:
        parquet_path = f"{dataset_category}/{dataset}/datasets/FastSAM/tracked_objects.parquet"
        df = _fm.read_parquet(parquet_path)
        return df
    except Exception as e:
        st.warning(f"Tracked objects data not available: {e}")
        return None


@st.cache_data
def load_crop_box_data(_fm, dataset_category: str, dataset: str) -> Optional[dict]:
    """Load crop box data from JSON file."""
    try:
        crop_box_path = f"{dataset_category}/{dataset}/datasets/FastSAM/crop_box.json"
        crop_box_data = _fm.read_json(crop_box_path)
        return crop_box_data
    except Exception as e:
        st.warning(f"Crop box data not available: {e}")
        return None


@st.cache_data
def load_rgb_images(_fm, dataset_category: str, dataset: str) -> tuple[List[np.ndarray], List[str]]:
    """Load RGB images for video player."""
    try:
        rgb_folder_path = f"{dataset_category}/{dataset}/rgb_images"
        image_filenames = _fm.list_folder_contents(rgb_folder_path)
        
        if not image_filenames:
            return [], []
        
        images = []
        valid_filenames = []
        
        for filename in image_filenames[:100]:  # Limit to first 100 images for performance
            try:
                img = _fm.read_image(f"{rgb_folder_path}/{filename}")
                if img is not None:
                    images.append(img)
                    valid_filenames.append(filename)
            except Exception as e:
                st.warning(f"Could not load image {filename}: {e}")
                continue
        
        return images, valid_filenames
    except Exception as e:
        st.error(f"Error loading RGB images: {e}")
        return [], []


def check_prerequisites(fm, dataset_category: str, dataset: str) -> tuple[bool, str]:
    """Check if all prerequisites are met for dashboard display."""
    try:
        # Check if RGB images exist
        rgb_folder_path = f"{dataset_category}/{dataset}/rgb_images"
        rgb_images = fm.list_folder_contents(rgb_folder_path)
        
        if not rgb_images:
            return False, "RGB images not found. Please complete image processing first."
        
        # Check if FastSAM parquet exists using the same method as sidebar
        fastsam_parquet_path = f"{dataset_category}/{dataset}/datasets/FastSAM/fastsam_raw_results.parquet"
        try:
            if not fm.file_exists(fastsam_parquet_path):
                return False, "FastSAM processing not complete. Please run FastSAM processing first."
        except:
            return False, "FastSAM processing not complete. Please run FastSAM processing first."
        
        return True, "All prerequisites met."
        
    except Exception as e:
        return False, f"Error checking prerequisites: {e}"


def render_dashboard(fm, dataset_category: str, dataset: str, debug_mode: bool = False):
    """Render the main dashboard with video player and histograms."""
    
    # Check prerequisites first
    prerequisites_met, message = check_prerequisites(fm, dataset_category, dataset)
    
    if not prerequisites_met:
        st.warning(f"⚠️ {message}")
        st.info("Please complete the following steps in the sidebar:")
        st.markdown("1. **Process Images** - Convert RAW images to RGB and DOP")
        st.markdown("2. **Run FastSAM Processing** - Generate object detection results")
        st.markdown("3. **Return here** - View the dashboard with video player and analysis")
        return
    
    # Load data
    with st.spinner("Loading data..."):
        fastsam_df = load_fastsam_data(fm, dataset_category, dataset)
        tracked_objects_df = load_tracked_objects_data(fm, dataset_category, dataset)
        crop_box_data = load_crop_box_data(fm, dataset_category, dataset)
        images, frame_names = load_rgb_images(fm, dataset_category, dataset)
    
    if not images:
        st.warning("No RGB images available. Please process images first.")
        return
    
    # Create two-column layout with more space
    col1, col2 = st.columns([3, 2], gap="large")
    
    with col1:
        # Check if we have FastSAM data for annotations
        if fastsam_df is not None and len(fastsam_df) > 0:
            # Render annotated video player (uses original images, adjusts annotation coordinates)
            render_annotated_video_player_interface(images, frame_names, fastsam_df, crop_box_data)
        else:
            # Render regular video player without annotations
            render_video_player_interface(images, frame_names)
    
    with col2:
        # Render histograms
        render_histogram_interface(fastsam_df, tracked_objects_df)
    
    # Debug information
    if debug_mode:
        st.markdown("---")
        st.markdown("### 🐛 Debug Information")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Data Status:**")
            st.write(f"- FastSAM Data: {'✅ Loaded' if fastsam_df is not None else '❌ Not Available'}")
            st.write(f"- Tracked Objects: {'✅ Loaded' if tracked_objects_df is not None else '❌ Not Available'}")
            st.write(f"- RGB Images: {len(images)} loaded")
            
            if fastsam_df is not None:
                st.write(f"- FastSAM Records: {len(fastsam_df)}")
                st.write(f"- Unique Frames: {fastsam_df.select('frame_name').n_unique()}")
        
        with col2:
            st.markdown("**File Paths:**")
            st.write(f"- Dataset: {dataset_category}/{dataset}")
            st.write(f"- FastSAM Parquet: {dataset_category}/{dataset}/datasets/FastSAM/fastsam_raw_results.parquet")
            st.write(f"- Tracked Objects: {dataset_category}/{dataset}/datasets/FastSAM/tracked_objects.parquet")


def main():
    st.set_page_config(
        page_title="Object Count Dashboard",
        page_icon="assets/ZB_Logo_Color_NoBackground.svg",
        layout="wide"
    )
    
    st.title("Object Count Dashboard")
    
    # Render sidebar and get selections
    sidebar_data = render_sidebar()
    
    # Get selections
    selections = sidebar_data.get("selections", {})
    dataset_category = selections.get("dataset_category")
    dataset = selections.get("dataset")
    debug_mode = sidebar_data.get("debug", {}).get("debug_mode", False)
    
    # Initialize LakeFS
    fm = init_lake_fs()
    
    if not fm:
        st.error("Failed to initialize LakeFS. Please check your configuration.")
        return
    
    # Check if dataset is selected
    if not dataset_category or not dataset:
        st.info("Please select a dataset category and dataset from the sidebar to view the dashboard.")
        return
    
    # Render the main dashboard
    render_dashboard(fm, dataset_category, dataset, debug_mode)



if __name__ == "__main__":
    main()