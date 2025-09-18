import streamlit as st
import polars as pl
import numpy as np
import plotly.express as px
from typing import Optional


class HistogramVisualizer:
    """Component for displaying histograms based on FastSAM results."""

    def __init__(
        self,
        fastsam_df: Optional[pl.DataFrame] = None,
        tracked_objects_df: Optional[pl.DataFrame] = None,
    ):
        self.fastsam_df = fastsam_df
        self.tracked_objects_df = tracked_objects_df

        # Create placeholder data if no data provided
        if fastsam_df is None:
            self.fastsam_df = self._create_placeholder_fastsam_data()
        if tracked_objects_df is None:
            self.tracked_objects_df = self._create_placeholder_tracked_objects_data()

    def _create_placeholder_fastsam_data(self) -> pl.DataFrame:
        """Create placeholder FastSAM data for testing."""
        # Generate sample data
        np.random.seed(42)
        n_frames = 100
        n_objects_per_frame = np.random.poisson(
            3, n_frames
        )  # Average 3 objects per frame

        data = []
        track_id_counter = 0

        for frame_idx in range(n_frames):
            frame_name = f"frame_{frame_idx:04d}.jpg"
            n_objects = n_objects_per_frame[frame_idx]

            for obj_idx in range(n_objects):
                data.append(
                    {
                        "frame_name": frame_name,
                        "track_id": track_id_counter + obj_idx,
                        "box": [
                            np.random.uniform(0, 100),
                            np.random.uniform(0, 100),
                            np.random.uniform(100, 200),
                            np.random.uniform(100, 200),
                        ],
                        "mask": np.random.random((28, 28)).tolist(),  # Placeholder mask
                        "score": np.random.uniform(0.1, 0.9),
                    }
                )

            track_id_counter += n_objects

        return pl.DataFrame(data)

    def _create_placeholder_tracked_objects_data(self) -> pl.DataFrame:
        """Create placeholder tracked objects data for testing."""
        np.random.seed(42)
        n_tracks = 50

        data = []
        for track_id in range(n_tracks):
            # Generate random track properties
            length = np.random.uniform(10, 100)
            area = np.random.uniform(50, 500)
            score = np.random.uniform(0.3, 0.95)

            data.append(
                {"track_id": track_id, "length": length, "area": area, "score": score}
            )

        return pl.DataFrame(data)

    def render_score_histogram(self) -> None:
        """Render histogram of detection scores."""
        if self.fastsam_df is None or len(self.fastsam_df) == 0:
            st.warning("No FastSAM data available for score histogram")
            return

        # Convert to pandas for plotly
        df_pandas = self.fastsam_df.to_pandas()

        fig = px.histogram(
            df_pandas,
            x="score",
            title="Detection Score Distribution",
            labels={"score": "Detection Score", "count": "Number of Detections"},
            nbins=20,
        )

        fig.update_layout(
            xaxis_title="Detection Score", yaxis_title="Count", showlegend=False
        )

        st.plotly_chart(fig, width="stretch")

    def render_track_length_histogram(self) -> None:
        """Render histogram of track lengths."""
        if self.tracked_objects_df is None or len(self.tracked_objects_df) == 0:
            st.warning("No tracked objects data available for length histogram")
            return

        # Convert to pandas for plotly
        df_pandas = self.tracked_objects_df.to_pandas()

        fig = px.histogram(
            df_pandas,
            x="length",
            title="Track Length Distribution",
            labels={"length": "Track Length (pixels)", "count": "Number of Tracks"},
            nbins=20,
        )

        fig.update_layout(
            xaxis_title="Track Length (pixels)", yaxis_title="Count", showlegend=False
        )

        st.plotly_chart(fig, width="stretch")

    def render_track_area_histogram(self) -> None:
        """Render histogram of track areas."""
        if self.tracked_objects_df is None or len(self.tracked_objects_df) == 0:
            st.warning("No tracked objects data available for area histogram")
            return

        # Convert to pandas for plotly
        df_pandas = self.tracked_objects_df.to_pandas()

        fig = px.histogram(
            df_pandas,
            x="area",
            title="Track Area Distribution",
            labels={"area": "Track Area (pixels²)", "count": "Number of Tracks"},
            nbins=20,
        )

        fig.update_layout(
            xaxis_title="Track Area (pixels²)", yaxis_title="Count", showlegend=False
        )

        st.plotly_chart(fig, width="stretch")

    def render_objects_per_frame_histogram(self) -> None:
        """Render histogram of objects per frame."""
        if self.fastsam_df is None or len(self.fastsam_df) == 0:
            st.warning("No FastSAM data available for objects per frame histogram")
            return

        # Count objects per frame
        objects_per_frame = (
            self.fastsam_df.group_by("frame_name")
            .agg(pl.count().alias("object_count"))
            .sort("frame_name")
        )

        # Convert to pandas for plotly
        df_pandas = objects_per_frame.to_pandas()

        # Create a bar chart instead of histogram
        fig = px.bar(
            df_pandas,
            x="frame_name",
            y="object_count",
            title="Objects Detected per Frame",
            labels={
                "frame_name": "Frame Index",
                "object_count": "Number of Objects Detected",
            },
        )

        # Rotate x-axis labels for better readability
        fig.update_layout(
            xaxis_title="Frame Index",
            yaxis_title="Number of Objects Detected",
            showlegend=False,
            xaxis_tickangle=-45,
        )

        st.plotly_chart(fig, width="stretch")

    def render_summary_stats(self) -> None:
        """Render summary statistics."""
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            if self.fastsam_df is not None and len(self.fastsam_df) > 0:
                total_detections = len(self.fastsam_df)
                st.metric("Total Detections", total_detections)
            else:
                st.metric("Total Detections", "N/A")

        with col2:
            if self.tracked_objects_df is not None and len(self.tracked_objects_df) > 0:
                total_tracks = len(self.tracked_objects_df)
                st.metric("Total Tracks", total_tracks)
            else:
                st.metric("Total Tracks", "N/A")

        with col3:
            if self.fastsam_df is not None and len(self.fastsam_df) > 0:
                unique_frames = self.fastsam_df.select("frame_name").n_unique()
                st.metric("Unique Frames", unique_frames)
            else:
                st.metric("Unique Frames", "N/A")

        with col4:
            if self.tracked_objects_df is not None and len(self.tracked_objects_df) > 0:
                avg_score = self.tracked_objects_df.select("score").mean().item()
                st.metric("Avg Track Score", f"{avg_score:.3f}")
            else:
                st.metric("Avg Track Score", "N/A")

    def render_all_histograms(self) -> None:
        """Render all histogram visualizations."""
        # Summary stats
        self.render_summary_stats()

        st.markdown("---")

        # Only show objects per frame histogram
        self.render_objects_per_frame_histogram()


def create_histogram_visualizer(
    fastsam_df: Optional[pl.DataFrame] = None,
    tracked_objects_df: Optional[pl.DataFrame] = None,
) -> HistogramVisualizer:
    """Create a histogram visualizer instance."""
    return HistogramVisualizer(fastsam_df, tracked_objects_df)


def render_histogram_interface(
    fastsam_df: Optional[pl.DataFrame] = None,
    tracked_objects_df: Optional[pl.DataFrame] = None,
) -> HistogramVisualizer:
    """Render the complete histogram interface."""
    visualizer = create_histogram_visualizer(fastsam_df, tracked_objects_df)
    visualizer.render_all_histograms()
    return visualizer
