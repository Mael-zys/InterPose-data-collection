import os
import gradio as gr
import argparse
from functools import lru_cache
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def get_available_indices(physics_refine_path):
    """Get all available video indices."""
    if not os.path.exists(physics_refine_path):
        logger.error(f"Physics refine path {physics_refine_path} does not exist")
        return []
    
    indices = set()
    for filename in os.listdir(physics_refine_path):
        if filename.startswith('final') and filename.endswith('.mp4'):
            # Extract the index, e.g. final1.mp4 -> 1
            try:
                index_str = filename[5:-4]  # Strip 'final' and '.mp4'
                index = int(index_str)
                indices.add(index)
            except ValueError:
                continue
    
    return sorted(list(indices))

def load_video_set(index, physics_refine_path):
    """Load the three video files for a specific index."""
    final_path = os.path.join(physics_refine_path, f"final{index}.mp4")
    phc_path = os.path.join(physics_refine_path, f"phc_{index}.mp4")
    dm_path = os.path.join(physics_refine_path, f"dm_{index}.mp4")
    
    # Check whether each file exists
    final_video = final_path if os.path.exists(final_path) else None
    phc_video = phc_path if os.path.exists(phc_path) else None
    dm_video = dm_path if os.path.exists(dm_path) else None
    
    return final_video, phc_video, dm_video

def update_single_video_display(video_index, physics_refine_path):
    """Update the display data for one video set."""
    final_video, phc_video, dm_video = load_video_set(video_index, physics_refine_path)
    
    # Return video paths and label text
    return (
        final_video,
        f"Final Video - Index {video_index}",
        phc_video,
        dm_video,
        f"PHC Video - Index {video_index}",
        f"DM Video - Index {video_index}"
    )

def main(args):
    physics_refine_path = args.physics_refine_path
    
    # Collect all available indices
    available_indices = get_available_indices(physics_refine_path)
    
    if not available_indices:
        logger.error("No valid video indices found")
        print(f"Error: no valid video files were found in {physics_refine_path}")
        return
    
    logger.info(f"Found video indices: {available_indices}")

    with gr.Blocks(css="""
        .video-row-final { 
            border: 3px solid #ff6b6b; 
            background-color: #fff5f5;
            padding: 15px;
            border-radius: 10px;
            margin: 10px 0;
        }
        .video-row-comparison { 
            border: 3px solid #4ecdc4; 
            background-color: #f0fffe;
            padding: 15px;
            border-radius: 10px;
            margin: 10px 0;
        }
        .control-section {
            background-color: #f8f9fa;
            padding: 20px;
            border-radius: 8px;
            margin: 15px 0;
            border: 2px solid #dee2e6;
        }
        .video-label {
            font-size: 14px;
            font-weight: bold;
            color: #333;
        }
        .row-group {
            margin-bottom: 20px;
        }
        /* Video size limits */
        .gradio-video {
            max-width: 400px !important;
            max-height: 300px !important;
        }
        .gradio-video video {
            max-width: 400px !important;
            max-height: 300px !important;
            width: auto !important;
            height: auto !important;
        }
        /* Make the Final video slightly larger */
        .final-video-container .gradio-video {
            max-width: 700px !important;
            max-height: 400px !important;
        }
        .final-video-container .gradio-video video {
            max-width: 500px !important;
            max-height: 350px !important;
        }
        /* Keep the comparison videos smaller */
        .comparison-video-container .gradio-video {
            max-width: 350px !important;
            max-height: 250px !important;
        }
        .comparison-video-container .gradio-video video {
            max-width: 350px !important;
            max-height: 250px !important;
        }
    """) as demo:
        gr.Markdown(f"# 🎬 Physics Refine Video Viewer")
        gr.Markdown(f"**Video Path:** `{physics_refine_path}`")
        gr.Markdown(f"**Available Indices:** {', '.join(map(str, available_indices))}")
        
        # Control panel
        with gr.Group(elem_classes=["control-section"]):
            gr.Markdown("### 🎯 Video Navigation Control")
            
            # Video index slider
            video_index_slider = gr.Slider(
                minimum=min(available_indices),
                maximum=max(available_indices),
                value=available_indices[0],  # Default to the first available index
                step=1,
                label=f"Current Video Index (Available: {', '.join(map(str, available_indices))})",
                interactive=True
            )
        
        # Global video controls
        with gr.Row():
            global_play = gr.Button("▶️ Play All Videos", variant="primary")
            global_pause = gr.Button("⏸️ Pause All Videos")
            global_reset = gr.Button("⏮️ Reset All Videos")
        
        # Single video-set display
        with gr.Group(elem_classes=["row-group"]):
            gr.Markdown("### Current Video Set")
            
            # Final video row
            with gr.Group(elem_classes=["video-row-final", "final-video-container"]):
                gr.Markdown("#### Final Video")
                with gr.Row():
                    final_play_btn = gr.Button("▶️ Play Final", variant="secondary", size="sm")
                    final_pause_btn = gr.Button("⏸️ Pause Final", size="sm")
                    final_reset_btn = gr.Button("⏮️ Reset Final", size="sm")
                
                final_video = gr.Video(label="Final Video", elem_id="final_video", width=500, height=350)
                final_label = gr.Textbox(label="Final Video Info", interactive=False, elem_classes=["video-label"])
            
            # PHC and DM comparison row
            with gr.Group(elem_classes=["video-row-comparison", "comparison-video-container"]):
                gr.Markdown("#### PHC vs DM Comparison")
                with gr.Row():
                    comparison_play_btn = gr.Button("▶️ Play Comparison", variant="secondary", size="sm")
                    comparison_pause_btn = gr.Button("⏸️ Pause Comparison", size="sm")
                    comparison_reset_btn = gr.Button("⏮️ Reset Comparison", size="sm")
                
                with gr.Row():
                    phc_video = gr.Video(label="PHC Video", elem_id="phc_video", width=350, height=250)
                    dm_video = gr.Video(label="DM Video", elem_id="dm_video", width=350, height=250)
                
                with gr.Row():
                    phc_label = gr.Textbox(label="PHC Video Info", interactive=False, elem_classes=["video-label"])
                    dm_label = gr.Textbox(label="DM Video Info", interactive=False, elem_classes=["video-label"])
                
        # Video control JS
        final_play_btn.click(
            fn=None,
            js="""
            () => {
                const videoElement = document.getElementById('final_video');
                if (videoElement) {
                    const video = videoElement.querySelector('video');
                    if (video) {
                        video.currentTime = 0;
                        video.play();
                    }
                }
            }
            """
        )
        
        final_pause_btn.click(
            fn=None,
            js="""
            () => {
                const videoElement = document.getElementById('final_video');
                if (videoElement) {
                    const video = videoElement.querySelector('video');
                    if (video) {
                        video.pause();
                    }
                }
            }
            """
        )
        
        final_reset_btn.click(
            fn=None,
            js="""
            () => {
                const videoElement = document.getElementById('final_video');
                if (videoElement) {
                    const video = videoElement.querySelector('video');
                    if (video) {
                        video.currentTime = 0;
                        video.pause();
                    }
                }
            }
            """
        )
        
        # Comparison video control JS
        comparison_play_btn.click(
            fn=None,
            js="""
            () => {
                const videoIds = ['phc_video', 'dm_video'];
                videoIds.forEach(id => {
                    const videoElement = document.getElementById(id);
                    if (videoElement) {
                        const video = videoElement.querySelector('video');
                        if (video) {
                            video.currentTime = 0;
                            video.play();
                        }
                    }
                });
            }
            """
        )
        
        comparison_pause_btn.click(
            fn=None,
            js="""
            () => {
                const videoIds = ['phc_video', 'dm_video'];
                videoIds.forEach(id => {
                    const videoElement = document.getElementById(id);
                    if (videoElement) {
                        const video = videoElement.querySelector('video');
                        if (video) {
                            video.pause();
                        }
                    }
                });
            }
            """
        )
        
        comparison_reset_btn.click(
            fn=None,
            js="""
            () => {
                const videoIds = ['phc_video', 'dm_video'];
                videoIds.forEach(id => {
                    const videoElement = document.getElementById(id);
                    if (videoElement) {
                        const video = videoElement.querySelector('video');
                        if (video) {
                            video.currentTime = 0;
                            video.pause();
                        }
                    }
                });
            }
            """
        )
        
        def update_display(video_index):
            """Update the displayed videos."""
            # Ensure the index stays within the available range
            if video_index not in available_indices:
                # Pick the closest available index
                video_index = min(available_indices, key=lambda x: abs(x - video_index))
            
            # Load the video data
            final_vid, final_lbl, phc_vid, dm_vid, phc_lbl, dm_lbl = update_single_video_display(video_index, physics_refine_path)
            
            return [
                gr.update(value=final_vid),  # final_video
                gr.update(value=final_lbl),  # final_label
                gr.update(value=phc_vid),    # phc_video
                gr.update(value=dm_vid),     # dm_video
                gr.update(value=phc_lbl),    # phc_label
                gr.update(value=dm_lbl)      # dm_label
            ]
        
        # Bind slider updates
        video_index_slider.change(
            fn=update_display,
            inputs=[video_index_slider],
            outputs=[final_video, final_label, phc_video, dm_video, phc_label, dm_label]
        )
        
        # Global video controls
        global_play.click(
            fn=None,
            js="""
            () => {
                document.querySelectorAll('video').forEach(video => {
                    video.currentTime = 0;
                    video.play();
                });
            }
            """
        )
        
        global_pause.click(
            fn=None,
            js="""
            () => {
                document.querySelectorAll('video').forEach(video => {
                    video.pause();
                });
            }
            """
        )
        
        global_reset.click(
            fn=None,
            js="""
            () => {
                document.querySelectorAll('video').forEach(video => {
                    video.currentTime = 0;
                    video.pause();
                });
            }
            """
        )
        
        # Initial load
        demo.load(
            fn=update_display,
            inputs=[video_index_slider],
            outputs=[final_video, final_label, phc_video, dm_video, phc_label, dm_label]
        )

    demo.launch(allowed_paths=[physics_refine_path], share=True)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--physics_refine_path", type=str, default="physics_refine", 
                       help="Path to the physics_refine folder containing mp4 videos")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    main(args)
