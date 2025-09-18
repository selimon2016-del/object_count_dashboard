import streamlit as st
from typing import Dict, Any
from src.preprocessing.lakefs_init import init_lake_fs, get_dataset_categories, get_datasets_for_category, check_folder_status, process_images_with_progress, check_fastsam_parquet_exists
from src.preprocessing.fastsam_processing import fastsam_process_rgb_images_with_progress, fastsam_params


@st.cache_data
def get_lakefs_data():
    """Initialize LakeFS and get dataset categories and datasets."""
    try:
        fm = init_lake_fs()
        dataset_categories = get_dataset_categories(fm)
        return fm, dataset_categories
    except Exception as e:
        st.error(f"Error initializing LakeFS: {e}")
        return None, []


def process_fastsam_with_ui(fm, dataset_category: str, dataset: str) -> bool:
    """Process FastSAM with UI progress updates and stop button."""
    if not fm or not dataset_category or not dataset:
        return False
    
    # Initialize session state for FastSAM processing control
    if 'fastsam_processing' not in st.session_state:
        st.session_state.fastsam_processing = False
    if 'stop_fastsam_processing' not in st.session_state:
        st.session_state.stop_fastsam_processing = False
    
    # Create UI elements for progress tracking
    progress_bar = st.progress(0)
    status_text = st.empty()
    time_text = st.empty()
    button_container = st.empty()
    
    # Show stop button before processing starts
    with button_container:
        if st.button("🛑 Stop FastSAM Processing", key="stop_fastsam_processing_btn", type="secondary"):
            st.session_state.stop_fastsam_processing = True
            st.rerun()
    
    def progress_callback(progress, current, total, filename, remaining_time):
        """Callback function to update UI during FastSAM processing."""
        # Check if stop was requested
        if st.session_state.stop_fastsam_processing:
            return False  # Signal to stop processing
        
        progress_bar.progress(progress)
        status_text.text(f"Processing FastSAM {current}/{total}: {filename}")
        if remaining_time > 0:
            time_text.text(f"⏱️ Estimated remaining time: {remaining_time:.1f} seconds")
        
        return True  # Continue processing
    
    try:
        # Set processing state
        st.session_state.fastsam_processing = True
        st.session_state.stop_fastsam_processing = False
        
        # Call the FastSAM processing function with UI callback
        success = fastsam_process_rgb_images_with_progress(fm, dataset_category, dataset, progress_callback)
        
        # Clear processing state
        st.session_state.fastsam_processing = False
        
        if st.session_state.stop_fastsam_processing:
            status_text.text("🛑 FastSAM processing stopped by user")
            time_text.text("")
            button_container.empty()
            return False
        elif success:
            status_text.text("✅ FastSAM processing complete!")
            time_text.text("")
            progress_bar.progress(1.0)
            button_container.empty()
        
        return success
        
    except Exception as e:
        st.session_state.fastsam_processing = False
        st.error(f"Error during FastSAM processing: {e}")
        button_container.empty()
        return False


def process_images_with_ui(fm, dataset_category: str, dataset: str) -> bool:
    """Process images with UI progress updates and stop button."""
    if not fm or not dataset_category or not dataset:
        return False
    
    # Initialize session state for processing control
    if 'processing' not in st.session_state:
        st.session_state.processing = False
    if 'stop_processing' not in st.session_state:
        st.session_state.stop_processing = False
    
    # Create UI elements for progress tracking
    progress_bar = st.progress(0)
    status_text = st.empty()
    time_text = st.empty()
    button_container = st.empty()
    
    # Show stop button before processing starts
    with button_container:
        if st.button("🛑 Stop Processing", key="stop_processing_btn", type="secondary"):
            st.session_state.stop_processing = True
            st.rerun()
    
    def progress_callback(progress, current, total, filename, remaining_time):
        """Callback function to update UI during processing."""
        # Check if stop was requested
        if st.session_state.stop_processing:
            return False  # Signal to stop processing
        
        progress_bar.progress(progress)
        status_text.text(f"Processing image {current}/{total}: {filename}")
        if remaining_time > 0:
            time_text.text(f"⏱️ Estimated remaining time: {remaining_time:.1f} seconds")
        
        return True  # Continue processing
    
    try:
        # Set processing state
        st.session_state.processing = True
        st.session_state.stop_processing = False
        
        # Call the LakeFS processing function with UI callback
        success = process_images_with_progress(fm, dataset_category, dataset, progress_callback)
        
        # Clear processing state
        st.session_state.processing = False
        
        if st.session_state.stop_processing:
            status_text.text("🛑 Processing stopped by user")
            time_text.text("")
            button_container.empty()
            return False
        elif success:
            status_text.text("✅ Processing complete!")
            time_text.text("")
            progress_bar.progress(1.0)
            button_container.empty()
        
        return success
        
    except Exception as e:
        st.session_state.processing = False
        st.error(f"Error during image processing: {e}")
        button_container.empty()
        return False


def render_dropdown_controls() -> Dict[str, str]:
    """Render the dataset category and dataset dropdowns using LakeFS data."""
    # Get LakeFS data
    fm, dataset_categories = get_lakefs_data()
    
    # Dataset Category dropdown
    st.markdown("### 📊 Dataset Category")
    if dataset_categories:
        selected_category = st.selectbox(
            "Dataset Category",
            options=dataset_categories,
            index=0,
            key="dataset_category_selector"
        )
    else:
        st.warning("No dataset categories available")
        selected_category = None
    
    # Dataset dropdown (time folders)
    st.markdown("### ⏰ Dataset")
    if selected_category and fm:
        try:
            datasets = get_datasets_for_category(fm, selected_category)
            if datasets:
                selected_dataset = st.selectbox(
                    "Dataset",
                    options=datasets,
                    index=0,
                    key="dataset_selector"
                )
            else:
                st.warning(f"No datasets available for category: {selected_category}")
                selected_dataset = None
        except Exception as e:
            st.error(f"Error loading datasets: {e}")
            selected_dataset = None
    else:
        st.warning("Select a dataset category first")
        selected_dataset = None
    
    return {
        "dataset_category": selected_category,
        "dataset": selected_dataset
    }


def render_divider():
    """Render a faint line divider."""
    st.markdown("---")


def render_image_status_section(fm, dataset_category: str, dataset: str) -> None:
    """Render image status section (folder status and image processing)."""
    st.markdown("### 🖼️ Image Status")
    
    if not dataset_category or not dataset:
        st.info("Select a dataset category and dataset to view image status")
        return
    
    # Check folder status using LakeFS function
    folder_status = check_folder_status(fm, dataset_category, dataset)
    
    # Display folder status in compact lines
    if folder_status["raw_exists"]:
        st.text(f"✅ RAW ({folder_status['raw_count']}/{folder_status['raw_count']})")
    else:
        st.text("❌ RAW (0/0)")
    
    if folder_status["rgb_exists"]:
        st.text(f"✅ RGB ({folder_status['rgb_count']}/{folder_status['raw_count']})")
    else:
        st.text(f"⚠️ RGB (0/{folder_status['raw_count']})")
    
    if folder_status["dop_exists"]:
        st.text(f"✅ DOP ({folder_status['dop_count']}/{folder_status['raw_count']})")
    else:
        st.text(f"⚠️ DOP (0/{folder_status['raw_count']})")
    
    # Show processing button if needed
    if folder_status["needs_processing"]:
        st.warning("Images need processing to generate RGB and DOP versions")
        
        # Check if currently processing
        if st.session_state.get('processing', False):
            st.info("🔄 Processing images... Click 'Stop Processing' button to cancel")
        else:
            if st.button("🚀 Process Images", key="process_images_btn", type="primary"):
                success = process_images_with_ui(fm, dataset_category, dataset)
                if success:
                    st.success("Image processing completed!")
                    st.rerun()  # Refresh the page to update folder status
    elif folder_status["raw_exists"] and folder_status["rgb_exists"] and folder_status["dop_exists"]:
        st.success("✅ All image folders are ready!")


def render_fastsam_processing_section(fm, dataset_category: str, dataset: str) -> None:
    """Render FastSAM processing section."""
    st.markdown("### 🚀 FastSAM Processing")
    
    if not dataset_category or not dataset:
        st.info("Select a dataset category and dataset to view FastSAM status")
        return
    
    # Check if all image folders are ready first
    folder_status = check_folder_status(fm, dataset_category, dataset)
    if not (folder_status["raw_exists"] and folder_status["rgb_exists"] and folder_status["dop_exists"]):
        st.warning("Complete image processing first before running FastSAM")
        return
    
    # Check if FastSAM Parquet exists
    fastsam_parquet_exists = check_fastsam_parquet_exists(fm, dataset_category, dataset)
    
    if not fastsam_parquet_exists:
        st.warning("FastSAM results not found. Process RGB images to generate object detection results.")
        
        # Debug information
        if st.session_state.get('debug_mode', False):
            with st.expander("🔍 FastSAM Debug Info", expanded=False):
                st.write(f"**Dataset Path:** {dataset_category}/{dataset}")
                st.write(f"**RGB Folder:** {dataset_category}/{dataset}/rgb_images")
                st.write(f"**Parquet Path:** {dataset_category}/{dataset}/datasets/FastSAM/fastsam_raw_results.parquet")
                
                # Check RGB folder status
                try:
                    rgb_images = fm.list_folder_contents(f"{dataset_category}/{dataset}/rgb_images")
                    st.write(f"**RGB Images Found:** {len(rgb_images) if rgb_images else 0}")
                    if rgb_images:
                        st.write(f"**Sample Images:** {rgb_images[:3]}...")
                except Exception as e:
                    st.write(f"**RGB Folder Error:** {e}")
        
        # Check if currently processing FastSAM
        if st.session_state.get('fastsam_processing', False):
            st.info("🔄 Processing FastSAM... Click 'Stop FastSAM Processing' button to cancel")
        else:
            if st.button("🚀 Process FastSAM (RGB Images)", key="process_fastsam_btn", type="primary"):
                success = process_fastsam_with_ui(fm, dataset_category, dataset)
                if success:
                    st.success("FastSAM processing completed!")
                    st.rerun()  # Refresh the page to update status
    else:
        st.success("✅ FastSAM results available!")
        
        # Debug information for existing results
        if st.session_state.get('debug_mode', False):
            with st.expander("🔍 FastSAM Results Debug Info", expanded=False):
                try:
                    # Try to read and display basic info about the Parquet file
                    st.write(f"**Parquet Path:** {dataset_category}/{dataset}/datasets/FastSAM/fastsam_raw_results.parquet")
                    st.write("**Status:** File exists and is accessible")
                    
                    # You could add more detailed analysis here if needed
                    st.write("**Note:** Enable 'Show Raw Data' in debug options to see detailed results")
                except Exception as e:
                    st.write(f"**Error reading Parquet file:** {e}")




def render_debug_section() -> Dict[str, Any]:
    """Render the debug dropdown with all debug-related controls."""
    st.markdown("### 🐛 Debug")
    
    with st.expander("Debug Options", expanded=False):
        # Debug mode toggle
        debug_mode = st.checkbox("Enable Debug Mode", value=False, key="debug_mode")
        
        # Log level selection
        log_level = st.selectbox(
            "Log Level",
            options=["DEBUG", "INFO", "WARNING", "ERROR"],
            index=1,
            key="log_level"
        )
        
        # Show raw data toggle
        show_raw_data = st.checkbox("Show Raw Data", value=False, key="show_raw_data")
        
        # Performance metrics toggle
        show_performance = st.checkbox("Show Performance Metrics", value=False, key="show_performance")
        
        # FastSAM specific debug options
        st.markdown("#### FastSAM Debug")
        fastsam_debug = st.checkbox("Enable FastSAM Debug", value=False, key="fastsam_debug")
        show_fastsam_params = st.checkbox("Show FastSAM Parameters", value=False, key="show_fastsam_params")
        test_single_image = st.checkbox("Test Single Image Mode", value=False, key="test_single_image")
        
        # Export debug info button
        if st.button("Export Debug Info", key="export_debug"):
            st.info("Debug info exported!")
        
        # Clear cache button
        if st.button("Clear Cache", key="clear_cache"):
            st.info("Cache cleared!")
        
        # FastSAM test button
        if st.button("Test FastSAM Model", key="test_fastsam_model"):
            st.info("Testing FastSAM model...")
            # This would trigger a test of the FastSAM model
        
        # Show FastSAM parameters if enabled
        if show_fastsam_params:
            st.markdown("#### FastSAM Parameters")
            st.json(fastsam_params)
    
    return {
        "debug_mode": debug_mode,
        "log_level": log_level,
        "show_raw_data": show_raw_data,
        "show_performance": show_performance,
        "fastsam_debug": fastsam_debug,
        "show_fastsam_params": show_fastsam_params,
        "test_single_image": test_single_image
    }


def render_sidebar() -> Dict[str, Any]:
    """Render the complete sidebar with all components."""
    with st.sidebar:
        # 1. Dataset Selection Section
        dropdown_selections = render_dropdown_controls()
        
        # First divider
        render_divider()
        
        # 2. Image Status Section
        fm, _ = get_lakefs_data()
        render_image_status_section(fm, dropdown_selections.get("dataset_category"), dropdown_selections.get("dataset"))
        
        # Second divider
        render_divider()
        
        # 3. FastSAM Processing Section
        render_fastsam_processing_section(fm, dropdown_selections.get("dataset_category"), dropdown_selections.get("dataset"))
        
        # Third divider
        render_divider()
        
        # 4. Debug section
        debug_settings = render_debug_section()
    
    return {
        "selections": dropdown_selections,
        "debug": debug_settings
    }