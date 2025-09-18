"""
HTML-based video viewer for better performance than Streamlit's image display.
This creates a proper video player using HTML5 and JavaScript.
"""

import streamlit as st
import numpy as np
import cv2
import base64
import io
from typing import List, Optional
from PIL import Image
import streamlit.components.v1 as components


class HTMLVideoViewer:
    """HTML-based video viewer with proper video controls and performance."""

    def __init__(self):
        """Initialize the HTML video viewer."""
        self.frames = []
        self.fps = 30.0
        self.current_frame = 0
        self.is_playing = False
        self.playback_speed = 1.0

    def set_frames(self, frames: List[np.ndarray], fps: float = 30.0):
        """
        Set the frames to display.

        Args:
            frames: List of image frames as numpy arrays
            fps: Frames per second for playback
        """
        self.frames = frames
        self.fps = fps
        self.current_frame = 0
        self.is_playing = False

    def frames_to_base64_images(
        self, max_width: int = 1200, max_height: int = 800
    ) -> List[str]:
        """
        Convert frames to base64 encoded images for HTML display.

        Args:
            max_width: Maximum width for display
            max_height: Maximum height for display

        Returns:
            List of base64 encoded image strings
        """
        if not self.frames:
            return []

        base64_images = []

        for i, frame in enumerate(self.frames):
            # Calculate scaling to fit within max dimensions while maintaining aspect ratio
            height, width = frame.shape[:2]
            scale = min(max_width / width, max_height / height, 1.0)  # Don't scale up

            if scale < 1.0:
                new_width = int(width * scale)
                new_height = int(height * scale)
                frame = cv2.resize(
                    frame, (new_width, new_height), interpolation=cv2.INTER_AREA
                )

            # Convert to RGB for display
            if len(frame.shape) == 3 and frame.shape[2] == 3:
                # BGR to RGB
                display_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            elif len(frame.shape) == 2:
                # Grayscale to RGB
                display_frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
            else:
                display_frame = frame

            # Convert to PIL Image
            pil_image = Image.fromarray(display_frame)

            # Convert to base64
            buffer = io.BytesIO()
            pil_image.save(buffer, format="JPEG", quality=85, optimize=True)
            img_str = base64.b64encode(buffer.getvalue()).decode()
            base64_images.append(f"data:image/jpeg;base64,{img_str}")

        return base64_images

    def create_html_player(
        self, base64_images: List[str], width: int = 1200, height: int = 800
    ) -> str:
        """
        Create HTML video player with JavaScript controls.

        Args:
            base64_images: List of base64 encoded images
            width: Player width
            height: Player height

        Returns:
            HTML string for the video player
        """
        if not base64_images:
            return "<p>No frames to display</p>"

        # Create JavaScript array of images
        images_js = "[" + ",".join([f'"{img}"' for img in base64_images]) + "]"

        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <style>
                .video-container {{
                    max-width: {width}px;
                    max-height: {height}px;
                    margin: 0 auto;
                    position: relative;
                    background: #000;
                    border-radius: 8px;
                    overflow: hidden;
                }}
                
                .video-frame {{
                    width: 100%;
                    height: auto;
                    display: block;
                    transition: opacity 0.1s ease;
                }}
                
                .controls {{
                    position: absolute;
                    bottom: 0;
                    left: 0;
                    right: 0;
                    background: linear-gradient(transparent, rgba(0,0,0,0.8));
                    padding: 20px;
                    display: flex;
                    align-items: center;
                    gap: 10px;
                    opacity: 0;
                    transition: opacity 0.3s ease;
                }}
                
                .video-container:hover .controls {{
                    opacity: 1;
                }}
                
                .control-btn {{
                    background: rgba(255,255,255,0.2);
                    border: none;
                    color: white;
                    padding: 8px 12px;
                    border-radius: 4px;
                    cursor: pointer;
                    font-size: 16px;
                    transition: background 0.2s ease;
                }}
                
                .control-btn:hover {{
                    background: rgba(255,255,255,0.3);
                }}
                
                .progress-bar {{
                    flex: 1;
                    height: 4px;
                    background: rgba(255,255,255,0.3);
                    border-radius: 2px;
                    cursor: pointer;
                    position: relative;
                }}
                
                .progress-fill {{
                    height: 100%;
                    background: #00ff00;
                    border-radius: 2px;
                    transition: width 0.1s ease;
                }}
                
                .time-display {{
                    color: white;
                    font-family: monospace;
                    font-size: 14px;
                    min-width: 80px;
                }}
                
                .speed-control {{
                    background: rgba(255,255,255,0.2);
                    border: none;
                    color: white;
                    padding: 4px 8px;
                    border-radius: 4px;
                    font-size: 12px;
                }}
                
                .speed-control option {{
                    background: #333;
                    color: white;
                }}
            </style>
        </head>
        <body>
            <div class="video-container" id="videoContainer">
                <img class="video-frame" id="videoFrame" src="{base64_images[0]}" alt="Video Frame">
                <div class="controls">
                    <button class="control-btn" id="playPauseBtn">▶</button>
                    <button class="control-btn" id="prevBtn">◀</button>
                    <button class="control-btn" id="nextBtn">▶</button>
                    <div class="progress-bar" id="progressBar">
                        <div class="progress-fill" id="progressFill"></div>
                    </div>
                    <div class="time-display" id="timeDisplay">1 / {len(base64_images)}</div>
                    <select class="speed-control" id="speedControl">
                        <option value="0.25">0.25x</option>
                        <option value="0.5">0.5x</option>
                        <option value="0.75">0.75x</option>
                        <option value="1" selected>1x</option>
                        <option value="1.25">1.25x</option>
                        <option value="1.5">1.5x</option>
                        <option value="2">2x</option>
                        <option value="4">4x</option>
                    </select>
                </div>
            </div>
            
            <script>
                const images = {images_js};
                let currentFrame = 0;
                let isPlaying = false;
                let playbackSpeed = 1.0;
                let animationId = null;
                
                const videoFrame = document.getElementById('videoFrame');
                const playPauseBtn = document.getElementById('playPauseBtn');
                const prevBtn = document.getElementById('prevBtn');
                const nextBtn = document.getElementById('nextBtn');
                const progressBar = document.getElementById('progressBar');
                const progressFill = document.getElementById('progressFill');
                const timeDisplay = document.getElementById('timeDisplay');
                const speedControl = document.getElementById('speedControl');
                
                function updateFrame() {{
                    videoFrame.src = images[currentFrame];
                    progressFill.style.width = ((currentFrame + 1) / images.length * 100) + '%';
                    timeDisplay.textContent = (currentFrame + 1) + ' / ' + images.length;
                }}
                
                function play() {{
                    isPlaying = true;
                    playPauseBtn.textContent = '⏸';
                    animate();
                }}
                
                function pause() {{
                    isPlaying = false;
                    playPauseBtn.textContent = '▶';
                    if (animationId) {{
                        cancelAnimationFrame(animationId);
                        animationId = null;
                    }}
                }}
                
                function animate() {{
                    if (!isPlaying) return;
                    
                    currentFrame = (currentFrame + 1) % images.length;
                    updateFrame();
                    
                    const delay = 1000 / (30 * playbackSpeed); // 30 FPS base
                    setTimeout(() => {{
                        if (isPlaying) {{
                            animationId = requestAnimationFrame(animate);
                        }}
                    }}, delay);
                }}
                
                function goToFrame(frameIndex) {{
                    currentFrame = Math.max(0, Math.min(frameIndex, images.length - 1));
                    updateFrame();
                }}
                
                // Event listeners
                playPauseBtn.addEventListener('click', () => {{
                    if (isPlaying) {{
                        pause();
                    }} else {{
                        play();
                    }}
                }});
                
                prevBtn.addEventListener('click', () => {{
                    pause();
                    currentFrame = Math.max(0, currentFrame - 1);
                    updateFrame();
                }});
                
                nextBtn.addEventListener('click', () => {{
                    pause();
                    currentFrame = Math.min(images.length - 1, currentFrame + 1);
                    updateFrame();
                }});
                
                progressBar.addEventListener('click', (e) => {{
                    const rect = progressBar.getBoundingClientRect();
                    const clickX = e.clientX - rect.left;
                    const percentage = clickX / rect.width;
                    const frameIndex = Math.floor(percentage * images.length);
                    goToFrame(frameIndex);
                }});
                
                speedControl.addEventListener('change', (e) => {{
                    playbackSpeed = parseFloat(e.target.value);
                }});
                
                // Keyboard controls
                document.addEventListener('keydown', (e) => {{
                    switch(e.key) {{
                        case ' ':
                            e.preventDefault();
                            if (isPlaying) pause(); else play();
                            break;
                        case 'ArrowLeft':
                            e.preventDefault();
                            pause();
                            currentFrame = Math.max(0, currentFrame - 1);
                            updateFrame();
                            break;
                        case 'ArrowRight':
                            e.preventDefault();
                            pause();
                            currentFrame = Math.min(images.length - 1, currentFrame + 1);
                            updateFrame();
                            break;
                    }}
                }});
                
                // Initialize
                updateFrame();
            </script>
        </body>
        </html>
        """

        return html

    def display_video_player(self, width: int = 1200, height: int = 800):
        """
        Display the video player in Streamlit.

        Args:
            width: Player width
            height: Player height
        """
        if not self.frames:
            st.warning("No frames to display")
            return

        # Convert frames to base64 images
        with st.spinner("Preparing video player..."):
            base64_images = self.frames_to_base64_images(width, height)

        if not base64_images:
            st.error("Failed to prepare images for display")
            return

        # Create and display HTML player
        html_player = self.create_html_player(base64_images, width, height)
        components.html(html_player, height=height + 100, scrolling=False)

    def get_frame_info(self) -> dict:
        """Get information about the current frame."""
        if not self.frames:
            return {}

        frame = self.frames[self.current_frame]
        height, width = frame.shape[:2]

        return {
            "frame_number": self.current_frame + 1,
            "total_frames": len(self.frames),
            "width": width,
            "height": height,
            "channels": frame.shape[2] if len(frame.shape) == 3 else 1,
            "dtype": str(frame.dtype),
            "min_value": float(np.min(frame)),
            "max_value": float(np.max(frame)),
            "mean_value": float(np.mean(frame)),
        }


def create_video_player(
    images: List[np.ndarray], frame_names: List[str]
) -> HTMLVideoViewer:
    """Create a video player instance."""
    player = HTMLVideoViewer()
    player.set_frames(images)
    return player


def render_video_player_interface(
    images: List[np.ndarray], frame_names: List[str], width: int = 1200
) -> HTMLVideoViewer:
    """Render the complete video player interface."""
    if not images or not frame_names:
        st.warning("No images available for video player")
        return None

    # Create video player
    player = create_video_player(images, frame_names)

    # Display the video player
    player.display_video_player(width, int(width * 0.75))  # 4:3 aspect ratio

    return player


def render_annotated_video_player_interface(
    images: List[np.ndarray],
    frame_names: List[str],
    fastsam_df,
    crop_box_data: Optional[dict],
    width: int = 1200,
) -> HTMLVideoViewer:
    """Render the video player interface with FastSAM annotations."""
    if not images or not frame_names:
        st.warning("No images available for video player")
        return None

    # Render annotation controls
    col1, col2 = st.columns(2)
    with col1:
        show_boxes = st.checkbox(
            "Show Bounding Boxes", value=True, key="annot_show_boxes"
        )
    with col2:
        show_masks = st.checkbox("Show Masks", value=True, key="annot_show_masks")

    # Process images with annotations based on selections
    annotated_images = []
    for i, (image, frame_name) in enumerate(zip(images, frame_names)):
        # Use original image (no cropping) and adjust annotation coordinates
        annotated_image = render_annotated_frame_with_selections(
            image,  # Use original image
            frame_name,
            fastsam_df,
            show_boxes,
            show_masks,
            crop_box_data,  # Pass crop data to adjust coordinates
        )
        annotated_images.append(annotated_image)

    # Create video player with annotated images
    player = create_video_player(annotated_images, frame_names)

    # Display the video player
    player.display_video_player(width, int(width * 0.75))  # 4:3 aspect ratio

    return player


def render_annotated_frame_with_selections(
    image: np.ndarray,
    frame_name: str,
    fastsam_df,
    show_boxes: bool,
    show_masks: bool,
    crop_box_data: Optional[dict] = None,
) -> np.ndarray:
    """Render annotated frame with specific box and mask selections."""
    if fastsam_df is None or len(fastsam_df) == 0:
        return image

    # If neither boxes nor masks are selected, return original image
    if not show_boxes and not show_masks:
        return image

    # Import here to avoid circular imports
    from src.gui_components.visualization.draw_annotated_frames import (
        AnnotatedFrameRenderer,
    )

    # Create renderer
    renderer = AnnotatedFrameRenderer(fastsam_df)

    # Draw annotated frame based on selections
    annotated_image = renderer.draw_annotated_frame(
        image,
        frame_name,
        show_boxes=show_boxes,
        show_masks=show_masks,
        crop_box_data=crop_box_data,
    )

    return annotated_image


def apply_crop_box(image: np.ndarray, crop_box_data: dict) -> np.ndarray:
    """Apply crop box to image based on saved crop data."""
    height, width = image.shape[:2]

    # Calculate crop boundaries
    left_crop = int(width * crop_box_data["left"])
    right_crop = int(width * (1 - crop_box_data["right"]))
    top_crop = int(height * crop_box_data["top"])
    bottom_crop = int(height * (1 - crop_box_data["bottom"]))

    # Apply crop
    cropped = image[top_crop:bottom_crop, left_crop:right_crop]

    return cropped
