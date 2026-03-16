from youtubesearchpython import VideosSearch
import yt_dlp
import os
from yt_dlp import YoutubeDL
import requests
import subprocess
import time
import cv2
import webvtt
from io import StringIO
import concurrent.futures
import numpy as np
import tempfile
import shutil
from scenedetect import open_video, SceneManager, split_video_ffmpeg
from scenedetect.detectors import ContentDetector
from scenedetect.video_splitter import split_video_ffmpeg
from scenedetect.frame_timecode import FrameTimecode
import math



def split_video_into_scenes(
        video_path: str,
        threshold: float = 27.0,
        target_height: int = 720,
        min_scene_length: float = 2.0,
        max_scene_length: float | None = None,
        quality_thresh: int = 720,
        output_fps: int = 30
) -> tuple[list[str], list[list[float]]]:
    """
    Split a video into scenes (or uniform chunks) and optionally down‑scale.
    Returns a list of output file paths and their corresponding [start, end] time spans.
    """

    video_name = os.path.splitext(os.path.basename(video_path))[0]
    output_dir = os.path.dirname(video_path)

    # ------------------------------------------------------------------ #
    #  Basic information
    # ------------------------------------------------------------------ #
    video = open_video(video_path)
    fps = video.frame_rate

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f'Cannot open/read {video_path}')

    video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cap.release()

    if video_height < quality_thresh and video_width < quality_thresh:
        raise ValueError(f'video quality < {quality_thresh}')

    # ------------------------------------------------------------------ #
    #  Scene detection
    # ------------------------------------------------------------------ #
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=threshold))
    scene_manager.detect_scenes(video, show_progress=True)
    scene_list = scene_manager.get_scene_list()

    processed_scenes: list[tuple[FrameTimecode, FrameTimecode]] = []
    time_spans: list[list[float]] = []
    output_file_list: list[str] = []
    scene_count = 0

    # ------------------------------------------------------------------ #
    #  Iterate over detected scenes
    # ------------------------------------------------------------------ #
    for i, scene in enumerate(scene_list):
        start_time = scene[0].get_seconds()
        end_time   = scene[1].get_seconds()
        duration   = end_time - start_time

        if duration >= min_scene_length:
            # If a scene is too long, split it further
            if max_scene_length and duration > max_scene_length:
                num_segments = math.ceil(duration / max_scene_length)
                seg_dur = duration / num_segments
                print(f' Scene {i+1}: {duration:.2f}s > max, split {num_segments}')

                for seg in range(num_segments):
                    seg_start = start_time + seg * seg_dur
                    seg_end   = min(seg_start + seg_dur, end_time)

                    processed_scenes.append((
                        FrameTimecode(int(seg_start * fps), fps),
                        FrameTimecode(int(seg_end   * fps), fps)
                    ))
                    time_spans.append([seg_start, seg_end])
                    scene_count += 1
                    output_file_list.append(
                        os.path.join(output_dir, f'{video_name}_part_{scene_count:03d}.mp4')
                    )
            else:
                # Keep the scene as‑is
                processed_scenes.append(scene)
                time_spans.append([start_time, end_time])
                scene_count += 1
                output_file_list.append(
                    os.path.join(output_dir, f'{video_name}_part_{scene_count:03d}.mp4')
                )
        else:
            print(f' Scene {i+1}: {duration:.2f}s < min, dropped')

    # ------------------------------------------------------------------ #
    #  No valid scenes? Build them manually
    # ------------------------------------------------------------------ #
    if not processed_scenes:
        try:
            video_duration = video.duration.get_seconds()
        except Exception:
            video_duration = 1e6  # fallback

        if max_scene_length and video_duration > max_scene_length:
            # Uniformly split the whole video
            num_segments = math.ceil(video_duration / max_scene_length)
            seg_dur = video_duration / num_segments
            print(f'No scene found, split whole video x{num_segments}')

            for seg in range(num_segments):
                seg_start = seg * seg_dur
                seg_end   = min((seg + 1) * seg_dur, video_duration)

                processed_scenes.append((
                    FrameTimecode(int(seg_start * fps), fps),
                    FrameTimecode(int(seg_end   * fps), fps)
                ))
                time_spans.append([seg_start, seg_end])
                output_file_list.append(
                    os.path.join(output_dir, f'{video_name}_part_{seg+1:03d}.mp4')
                )
        else:
            # If resolution already fits, just return original video
            if video_height <= target_height and fps == output_fps:
                time_spans = [[0, video_duration]]
                output_file_list = [video_path]
                return output_file_list, time_spans

            # Otherwise create a single full‑length scene
            print('No scene found, use whole video as one scene')
            processed_scenes.append((
                FrameTimecode(0, fps),
                FrameTimecode(int(video.duration.get_seconds() * fps), fps)
            ))
            time_spans.append([0, video_duration])
            output_file_list.append(
                os.path.join(output_dir, f'{video_name}_part_001.mp4')
            )

    # ------------------------------------------------------------------ #
    #  Split video with FFmpeg (scaling when needed)
    # ------------------------------------------------------------------ #
    scale_filter = (
        f"fps={output_fps},"
        f"scale='if(gt(ih,{target_height}),trunc(iw*{target_height}/ih/2)*2,"
        f"trunc(iw/2)*2)':"
        f"'if(gt(ih,{target_height}),{target_height},ih)'"
    )
    ffmpeg_args = f'-y -vf {scale_filter} -an'
    output_tpl  = f'{video_name}_part_$SCENE_NUMBER.mp4'

    split_video_ffmpeg(
        video_path,
        processed_scenes,
        show_progress=True,
        output_dir=output_dir,
        arg_override=ffmpeg_args,
        output_file_template=output_tpl
    )

    # ------------------------------------------------------------------ #
    #  Sort output by start time and return
    # ------------------------------------------------------------------ #
    sorted_pairs = sorted(zip(time_spans, output_file_list), key=lambda p: p[0][0])
    sorted_time_spans = [p[0] for p in sorted_pairs]
    sorted_results    = [p[1] for p in sorted_pairs]

    # Remove source file (comment out if you want to keep it)
    os.remove(video_path)

    return sorted_results, sorted_time_spans

def get_projected_bbox(verts, camera_R=np.eye(3), camera_T=np.zeros(3), focal_length=5000, img_size=(1080, 1920), frame_ids=None, flip_y=True):
    """
    Get bounding boxes of human mesh projected onto 2D image
    
    Args:
        verts: numpy array of shape (seq_len, num_vertices, 3) containing 3D vertex coordinates
        camera_R: camera rotation matrix, default is identity matrix
        camera_T: camera translation vector, default is zero vector
        focal_length: camera focal length, default is 5000
        img_size: image dimensions (height, width), default is (1080, 1920)
        frame_ids: Optional list of frame IDs corresponding to the verts sequence.
                  If provided, will return bboxes for all frames from frame_ids[0] to frame_ids[-1]
        flip_y: Whether to flip the y-coordinate during projection (default: True)
        
    Returns:
        List of bounding boxes, each as [xmin, ymin, xmax, ymax], for frames from frame_ids[0] to frame_ids[-1]
    """
    seq_len = verts.shape[0]
    
    # Apply camera transformation
    verts_transformed = np.zeros_like(verts)
    for i in range(seq_len):
        verts_transformed[i] = np.dot(verts[i], camera_R.T) + camera_T
    
    # Perspective projection
    height, width = img_size
    center = np.array([width / 2., height / 2.])
    
    # Calculate projected coordinates
    projected_verts = np.zeros((seq_len, verts.shape[1], 2))
    projected_verts[:, :, 0] = verts_transformed[:, :, 0] * focal_length / verts_transformed[:, :, 2] + center[0]
    
    # Apply y-coordinate with or without flipping based on flip_y parameter
    y_sign = -1 if flip_y else 1
    projected_verts[:, :, 1] = y_sign * verts_transformed[:, :, 1] * focal_length / verts_transformed[:, :, 2] + center[1]
    
    # Calculate bounding box for each mesh
    raw_bboxes = []
    for i in range(seq_len):
        xmin = np.min(projected_verts[i, :, 0])
        ymin = np.min(projected_verts[i, :, 1])
        xmax = np.max(projected_verts[i, :, 0])
        ymax = np.max(projected_verts[i, :, 1])
        
        # Ensure bounding box is within image boundaries
        xmin = max(0, xmin)
        ymin = max(0, ymin)
        xmax = min(width, xmax)
        ymax = min(height, ymax)
        
        raw_bboxes.append([xmin, ymin, xmax, ymax])
    
    # If frame_ids is not provided, return the raw bboxes
    if frame_ids is None:
        return raw_bboxes
    
    # Otherwise, create a continuous list of bboxes from frame_ids[0] to frame_ids[-1]
    # with [0,0,0,0] for missing frames
    continuous_bboxes = get_continuous_bboxes(raw_bboxes, frame_ids)
    
    return continuous_bboxes

def get_continuous_bboxes(raw_bboxes, frame_ids):
    start_frame = frame_ids[0]
    end_frame = frame_ids[-1]
    total_frames = end_frame - start_frame + 1
    
    continuous_bboxes = [[0, 0, 0, 0]] * total_frames
    
    # Map the calculated bboxes to their corresponding positions
    for i, frame_id in enumerate(frame_ids):
        idx = frame_id - start_frame
        if 0 <= idx < total_frames:  # Ensure index is valid
            continuous_bboxes[idx] = raw_bboxes[i]
    
    return continuous_bboxes

def get_video_duration_opencv(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Cannot open video file.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    duration = frame_count / fps if fps > 0 else 0
    width, height = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    return duration, fps, frame_count, width, height

def ffmpeg_crop_video(input_path, output_path, start_time, end_time, target_height=360, bboxes=None, original_size=None):
    """
    Crop and scale video using ffmpeg, and optionally draw per-frame bounding boxes using OpenCV.

    Args:
        input_path (str): Input video path
        output_path (str): Output video path
        start_time (float): Start time in seconds
        end_time (float): End time in seconds
        target_height (int): Target height to downscale, default 360
        bboxes (list): Optional list of [x1, y1, x2, y2] per frame.
        original_size (tuple): Original video size (width, height) for bbox scaling
    """
    duration = end_time - start_time
    if duration <= 1:
        raise ValueError("end_time must be greater than start_time")

    # Create output directory (if it doesn't exist)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_video = os.path.join(temp_dir, "temp_cropped.mp4")

        # Step 1: Crop and scale with ffmpeg (no bbox)
        scale_filter = (
            f"scale='if(gt(ih,{target_height}),trunc(iw*{target_height}/ih/2)*2,trunc(iw/2)*2)':"
            f"'if(gt(ih,{target_height}),{target_height},ih)'"
        )

        command = [
            'ffmpeg',
            '-y',
            '-threads', '4',
            '-i', input_path,
            '-ss', str(start_time),
            '-t', str(duration),
            '-vf', scale_filter,
            '-an',
            '-c:v', 'libx264',
            '-preset', 'fast',
            '-crf', '23',
            '-avoid_negative_ts', 'make_zero',
            '-reset_timestamps', '1',
            temp_video
        ]

        try:
            subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        except subprocess.CalledProcessError as e:
            print(f"Error in ffmpeg crop step: {e}")
            raise

        # If no bboxes, just rename the temp video
        if bboxes is None or len(bboxes) == 0:
            shutil.move(temp_video, output_path)
            print(f"Cropped and scaled video saved to {output_path}")
            return

        # Step 2: Draw bboxes with OpenCV
        cap = cv2.VideoCapture(temp_video)
        if not cap.isOpened():
            print(f"Error: Could not open temporary video {temp_video}")
            shutil.move(temp_video, output_path)
            return
            
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # print(f"Processing video: {width}x{height}, {actual_fps} fps, {total_frames} frames")
        # print(f"Number of bboxes provided: {len(bboxes)}")
        
        # Get original video size if not provided
        if original_size is None:
            # Try to get from original video
            orig_cap = cv2.VideoCapture(input_path)
            if orig_cap.isOpened():
                orig_width = int(orig_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                orig_height = int(orig_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                original_size = (orig_width, orig_height)
                orig_cap.release()
            else:
                # Estimate original size from first bbox
                if len(bboxes) > 0 and len(bboxes[0]) == 4:
                    max_x = max([b[2] for b in bboxes if len(b) == 4])
                    max_y = max([b[3] for b in bboxes if len(b) == 4])
                    if max_x > width or max_y > height:
                        original_size = (int(max_x * 1.1), int(max_y * 1.1))  # Add 10% margin
                    else:
                        original_size = (width, height)  # Assume no scaling
        
        # print(f"Original video size (estimated): {original_size}")

        if len(bboxes) != total_frames:
            # print(f"[Warning] Number of bboxes ({len(bboxes)}) ≠ number of frames ({total_frames})")
            if len(bboxes) < total_frames:
                bboxes = bboxes + [[0, 0, 0, 0]] * (total_frames - len(bboxes))
            else:
                bboxes = bboxes[:total_frames]

        # Try different encoders
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, actual_fps, (width, height))

        # Calculate scaling factors
        scale_x = width / original_size[0]
        scale_y = height / original_size[1]
        # print(f"Scaling factors: x={scale_x}, y={scale_y}")

        frame_idx = 0
        boxes_drawn = 0
        
        # Process video frame by frame, drawing corresponding bounding boxes
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx < len(bboxes):
                box = bboxes[frame_idx]
                if box and len(box) == 4:
                    # Scale bounding box coordinates
                    x1 = int(box[0] * scale_x)
                    y1 = int(box[1] * scale_y)
                    x2 = int(box[2] * scale_x)
                    y2 = int(box[3] * scale_y)
                    
                    # Ensure bounding box is within video bounds
                    x1 = max(0, min(x1, width-1))
                    y1 = max(0, min(y1, height-1))
                    x2 = max(0, min(x2, width-1))
                    y2 = max(0, min(y2, height-1))
                    
                    if x2 > x1 and y2 > y1:
                        # Draw bounding box
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)  # Red border
                        
                        # Optional: Add frame number to bounding box
                        cv2.putText(frame, f"{frame_idx}", (x1, y1-5), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                        
                        boxes_drawn += 1

            out.write(frame)
            frame_idx += 1

        cap.release()
        out.release()
        
        print(f"Video with bboxes saved to {output_path}")
        # print(f"Drew {boxes_drawn} bounding boxes out of {frame_idx} frames")
        
        # Create a temporary output path
        temp_h264_output = output_path + ".h264_tmp.mp4"

        ffmpeg_cmd = [
            'ffmpeg', '-y',
            '-i', output_path,
            '-c:v', 'libx264',
            '-preset', 'fast',
            '-crf', '23',
            temp_h264_output
        ]

        try:
            subprocess.run(ffmpeg_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            
            # Replace original file with the re-encoded one
            shutil.move(temp_h264_output, output_path)
            # print(f"Re-encoded video to H.264 saved to {output_path}")
        except subprocess.CalledProcessError as e:
            # print(f"[Warning] Failed to re-encode video to H.264: {e}")
            # Clean up temporary file if exists
            if os.path.exists(temp_h264_output):
                os.remove(temp_h264_output)

        time.sleep(0.0001)


def ffmpeg_crop_video_new(
    input_path,
    output_path,
    start_time,
    end_time,
    bboxes=None,
    original_size=None,
    extend_size=1.1,
    draw_bbox=True,
    crop_mode='dynamic',  # 'dynamic' or 'static'
):
    """
    Crop per-frame bbox region from video and optionally draw red bbox on cropped region.

    Args:
        input_path (str): input video path
        output_path (str): output video path
        start_time (float): crop start time in seconds
        end_time (float): crop end time in seconds
        bboxes (list): list of [x1, y1, x2, y2] (original video coordinates) per frame
        original_size (tuple): (width, height) of the original video (optional)
        extend_size (float): scale the crop region for extra context
        draw_bbox (bool): whether to draw red bbox on cropped frame
        crop_mode (str): 'dynamic' (default) or 'static' (crop using global max bbox region)
    Returns:
        dict: summary info: {"frame_count": ..., "crop_mode": ..., "crop_size": (...)}
    """
    import os, cv2, subprocess, tempfile, shutil, numpy as np, time

    assert crop_mode in ('dynamic', 'static'), f"Invalid crop_mode: {crop_mode}"

    def compute_static_crop_box_from_all_bboxes(scaled_boxes, frame_width, frame_height, extend_size=1.1):
        x1_all, y1_all, x2_all, y2_all = [], [], [], []
        for box in scaled_boxes:
            if box:
                x1, y1, x2, y2 = box
                x1_all.append(x1)
                y1_all.append(y1)
                x2_all.append(x2)
                y2_all.append(y2)
        if not x1_all:
            return None
        min_x1, min_y1 = min(x1_all), min(y1_all)
        max_x2, max_y2 = max(x2_all), max(y2_all)
        cx, cy = (min_x1 + max_x2) / 2, (min_y1 + max_y2) / 2
        half_w = (max_x2 - min_x1) * extend_size / 2
        half_h = (max_y2 - min_y1) * extend_size / 2
        crop_x1 = int(max(0, cx - half_w))
        crop_y1 = int(max(0, cy - half_h))
        crop_x2 = int(min(frame_width, cx + half_w))
        crop_y2 = int(min(frame_height, cy + half_h))
        crop_w = crop_x2 - crop_x1
        crop_h = crop_y2 - crop_y1
        if crop_w <= 0 or crop_h <= 0:
            return None
        return crop_x1, crop_y1, crop_x2, crop_y2, crop_w, crop_h

    duration = end_time - start_time
    if duration <= 1:
        raise ValueError("end_time must be greater than start_time")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_video = os.path.join(temp_dir, "temp_cropped.mp4")
        command = [
            'ffmpeg', '-y', '-threads', '4', '-i', input_path,
            '-ss', str(start_time), '-t', str(duration),
            '-an', '-c:v', 'libx264', '-preset', 'fast',
            '-crf', '23', '-avoid_negative_ts', 'make_zero',
            '-reset_timestamps', '1', temp_video
        ]
        subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

        if bboxes is None or len(bboxes) == 0:
            shutil.move(temp_video, output_path)
            print(f"Time-cropped video saved to {output_path}")
            return {"frame_count": 0, "crop_mode": crop_mode, "crop_size": None}

        cap = cv2.VideoCapture(temp_video)
        if not cap.isOpened():
            print(f"Error: Could not open temporary video {temp_video}")
            shutil.move(temp_video, output_path)
            return {"frame_count": 0, "crop_mode": crop_mode, "crop_size": None}

        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if original_size is None:
            orig_cap = cv2.VideoCapture(input_path)
            if orig_cap.isOpened():
                original_size = (
                    int(orig_cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    int(orig_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                )
                orig_cap.release()
            else:
                original_size = (width, height)

        if len(bboxes) != total_frames:
            if len(bboxes) < total_frames:
                bboxes = bboxes + [[0, 0, 0, 0]] * (total_frames - len(bboxes))
            else:
                bboxes = bboxes[:total_frames]

        scale_x = width / original_size[0]
        scale_y = height / original_size[1]

        scaled_boxes = []
        for box in bboxes:
            if not box or len(box) != 4 or box == [0, 0, 0, 0]:
                scaled_boxes.append(None)
                continue
            x1, x2 = sorted([int(box[0] * scale_x), int(box[2] * scale_x)])
            y1, y2 = sorted([int(box[1] * scale_y), int(box[3] * scale_y)])
            scaled_boxes.append([x1, y1, x2, y2])

        if crop_mode == 'static':
            crop_result = compute_static_crop_box_from_all_bboxes(scaled_boxes, width, height, extend_size)
            if crop_result is None:
                shutil.move(temp_video, output_path)
                print("No valid static crop region found.")
                return {"frame_count": 0, "crop_mode": crop_mode, "crop_size": None}
            crop_x1, crop_y1, crop_x2, crop_y2, crop_w, crop_h = crop_result
        else:
            crop_w = crop_h = 0
            for b in scaled_boxes:
                if b:
                    bw = int((b[2] - b[0]) * extend_size)
                    bh = int((b[3] - b[1]) * extend_size)
                    crop_w = max(crop_w, bw)
                    crop_h = max(crop_h, bh)
            crop_w = min(crop_w, width)
            crop_h = min(crop_h, height)

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, actual_fps, (crop_w, crop_h))
        if not out.isOpened():
            raise RuntimeError(f"Failed to create VideoWriter at {output_path}")

        black_frame = np.zeros((crop_h, crop_w, 3), dtype=np.uint8)
        frame_idx = 0
        last_valid_box = None

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            box = scaled_boxes[frame_idx] if frame_idx < len(scaled_boxes) else None
            if not box and last_valid_box:
                box = last_valid_box
            elif box:
                last_valid_box = box

            if crop_mode == 'static':
                cropped = frame[crop_y1:crop_y2, crop_x1:crop_x2]
                if draw_bbox and box:
                    x1, y1, x2, y2 = box
                    bx1 = max(0, x1 - crop_x1)
                    by1 = max(0, y1 - crop_y1)
                    bx2 = min(crop_w - 1, x2 - crop_x1)
                    by2 = min(crop_h - 1, y2 - crop_y1)
                    cv2.rectangle(cropped, (bx1, by1), (bx2, by2), (0, 0, 255), 2)
                out.write(cropped)
            else:
                if not box:
                    out.write(black_frame)
                    frame_idx += 1
                    continue
                x1, y1, x2, y2 = box
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                crop_x1_d = max(0, min(cx - crop_w // 2, width - crop_w))
                crop_y1_d = max(0, min(cy - crop_h // 2, height - crop_h))
                crop_x2_d = crop_x1_d + crop_w
                crop_y2_d = crop_y1_d + crop_h
                cropped = frame[crop_y1_d:crop_y2_d, crop_x1_d:crop_x2_d]
                if draw_bbox:
                    bx1 = max(0, x1 - crop_x1_d)
                    by1 = max(0, y1 - crop_y1_d)
                    bx2 = min(crop_w - 1, x2 - crop_x1_d)
                    by2 = min(crop_h - 1, y2 - crop_y1_d)
                    cv2.rectangle(cropped, (bx1, by1), (bx2, by2), (0, 0, 255), 2)
                out.write(cropped)
            frame_idx += 1

        cap.release()
        out.release()
        print(f"[INFO] Final video saved to {output_path}")

        temp_h264_output = output_path + ".h264_tmp.mp4"
        ffmpeg_cmd = [
            'ffmpeg', '-y', '-i', output_path,
            '-c:v', 'libx264', '-preset', 'fast', '-crf', '23', temp_h264_output
        ]
        try:
            subprocess.run(ffmpeg_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            shutil.move(temp_h264_output, output_path)
        except subprocess.CalledProcessError:
            if os.path.exists(temp_h264_output):
                os.remove(temp_h264_output)
        time.sleep(0.0001)

def split_video_if_long(input_path, output_dir, video_name, max_duration=60, target_height=360, max_workers=5, offset=0):
    """
    If video length exceeds max_duration seconds, split and process segments in parallel.
    Uses thread pool to process video cropping tasks in parallel.
    
    Parameters:
        input_path: Input video path
        output_dir: Output directory
        video_name: Output video filename prefix
        max_duration: Maximum duration for each segment (seconds)
        target_height: Target video height
        max_workers: Maximum number of worker threads, None means auto-determine
    """
    os.makedirs(output_dir, exist_ok=True)
    total_duration, fps, frame_count, width, height= get_video_duration_opencv(input_path)

    if total_duration <= max_duration and height <= target_height:
        print("Video is short enough, no need to split.")
        return [input_path], [[0, total_duration]]

    num_parts = int(total_duration // max_duration) + (1 if total_duration % max_duration > 0 else 0)
    
    # Prepare task list
    tasks = []
    for i in range(num_parts):
        start_time = i * max_duration
        end_time = min((i + 1) * max_duration, total_duration)
        if end_time - start_time < 3:
            continue
        output_path = os.path.join(output_dir, f"{video_name}_part_{i+1}.mp4")
        tasks.append((input_path, output_path, start_time, end_time, target_height))
    
    results = []
    time_spans = []
    
    # Use thread pool for parallel processing
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Create cropping tasks
        future_to_task = {
            executor.submit(
                ffmpeg_crop_video, 
                task[0], task[1], task[2], task[3], task[4]
            ): (i, task) for i, task in enumerate(tasks)
        }
        
        # Collect results
        for future in concurrent.futures.as_completed(future_to_task):
            task_idx, task = future_to_task[future]
            try:
                future.result()  # Wait for task completion
                results.append(task[1])  # output_path
                time_spans.append([task[2]+offset, task[3]+offset])  # [start_time, end_time]
                print(f"Successfully processed segment {task_idx+1}/{len(tasks)}")
            except Exception as e:
                print(f"Error processing segment {task_idx+1}: {e}")
    
    print(f"Processed {len(results)} segments in parallel")
    
    # Delete original file if needed
    os.remove(input_path)
    
    # Sort results by time order
    sorted_results = [x for _, x in sorted(zip(time_spans, results), key=lambda pair: pair[0][0])]
    sorted_time_spans = sorted(time_spans, key=lambda x: x[0])
    
    return sorted_results, sorted_time_spans

def search_youtube_videos(query, max_results=10, min_duration=0, max_duration=None):
    """
    Search YouTube videos with relevant keywords and duration constraints.

    Parameters:
        query: Search query string
        max_results: Maximum number of results to return
        min_duration: Minimum video duration in seconds
        max_duration: Maximum video duration in seconds

    Returns:
        List of video URLs matching the criteria
    """
    try:
        videos_search = VideosSearch(query, limit=max_results * 2)
        results = videos_search.result()
        
        video_urls = []
        for video in results.get('result', []):
            duration_str = video.get('duration')
            if duration_str and (min_duration > 0 or max_duration is not None):
                duration_parts = duration_str.split(':')
                total_seconds = 0
                if len(duration_parts) == 2:
                    minutes, seconds = map(int, duration_parts)
                    total_seconds = minutes * 60 + seconds
                elif len(duration_parts) == 3:
                    hours, minutes, seconds = map(int, duration_parts)
                    total_seconds = hours * 3600 + minutes * 60 + seconds
                else:
                    continue  

                if min_duration > 0 and total_seconds < min_duration:
                    continue
                if max_duration is not None and total_seconds > max_duration:
                    continue

            link = video.get('link')
            if link:
                video_urls.append(link)
            if len(video_urls) >= max_results:
                break

        return video_urls[:max_results]

    except Exception as e:
        print(f"Error searching YouTube: {e}")
        return []


def get_video_metadata_and_asr(url, lang='en', max_height=720, quality_thresh=360):
    ydl_opts = {
        'quiet': True,
        'skip_download': True,
        'format': f'bestvideo[height<={max_height}][ext=mp4]/bestvideo[height<={max_height}]'
    }

    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)

        title = info.get('title')
        tags = info.get('tags', [])
        categories = info.get('categories', [])
        thumbnail = info.get('thumbnail')
        duration = info.get('duration')  # in seconds
        description = info.get('description')

        # requested_formats or format
        width = height = None
        if 'requested_formats' in info:
            # For separate audio and video streams
            video_format = next((f for f in info['requested_formats'] if f.get('vcodec') != 'none'), None)
            if video_format:
                width = video_format.get('width')
                height = video_format.get('height')
        elif 'width' in info and 'height' in info:
            # Single stream
            width = info.get('width')
            height = info.get('height')

        if width and width < quality_thresh and height and height < quality_thresh:
            print(f"video quality less than {quality_thresh}")
            raise ValueError(f"video quality less than {quality_thresh}")

        # Get ASR (Automatic Speech Recognition) subtitle URL
        asr_text = None
        asr_structured = []
        auto_captions = info.get('automatic_captions', {})
        if lang in auto_captions:
            subtitles = auto_captions[lang]
            vtt_subs = [s for s in subtitles if s.get('ext') == 'vtt']
            if vtt_subs:
                vtt_url = vtt_subs[0]['url']
                try:
                    response = requests.get(vtt_url)
                    response.raise_for_status()
                    asr_text = response.text

                    # Parse VTT into structured data
                    vtt_io = StringIO(asr_text)
                    for caption in webvtt.read_buffer(vtt_io):
                        start_sec = time_str_to_seconds(caption.start)
                        end_sec = time_str_to_seconds(caption.end)
                        if end_sec - start_sec <= 0.02:
                            continue
                        text = caption.text.strip()
                        if text:
                            asr_structured.append({
                                "start": start_sec,
                                "end": end_sec,
                                "text": text
                            })
                except Exception as e:
                    print(f"Subtitle download failed: {e}")
        
        return {
            'title': title,
            'tags': tags,
            'categories': categories,
            'thumbnail': thumbnail,
            'duration_seconds': duration,
            'description': description,
            'asr_vtt': asr_text,              # Original VTT content
            'asr_structured': asr_structured  # Structured subtitles
        }

# Helper function: Convert VTT timestamp to seconds
def time_str_to_seconds(ts):
    """Convert '00:01:23.456' to seconds (float)."""
    h, m, s = ts.split(':')
    s, ms = s.split('.') if '.' in s else (s, '0')
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000

def extract_caption_segment(asr_structured, start_time, end_time):
    return [
        seg for seg in asr_structured
        if seg['end'] > start_time and seg['start'] < end_time
    ] if asr_structured is not None and len(asr_structured) > 0 else None

def clean_and_join_asr_text(asr_structured):
    if not asr_structured or len(asr_structured) == 0:
        return None
    
    # First extract all unique text lines
    all_lines = []
    for seg in asr_structured:
        lines = seg['text'].split('\n')
        for line in lines:
            line = line.strip()
            if line and line not in all_lines:
                all_lines.append(line)
    
    # Join unique lines into complete text
    return '. '.join(all_lines)

def download_thumbnail(thumbnail_url, save_path='thumbnail.jpg'):
    response = requests.get(thumbnail_url)
    if response.status_code == 200:
        with open(save_path, 'wb') as f:
            f.write(response.content)
        print(f"thumbnail saved: {save_path}")
    else:
        print("Download failed, status code:", response.status_code)

def download_video(video_url, output_dir="downloaded_videos", max_height=1024):
    """
    Download a YouTube video with error handling and format selection - video only, no audio
    
    Args:
        video_url: URL of the YouTube video
        output_dir: Directory to save the downloaded video
        max_height: Maximum video height to download (default: 1024p)
    
    Returns:
        Tuple of (path to downloaded video file, fps) or (None, None) if download fails
    """
    
    os.makedirs(output_dir, exist_ok=True)
    
    video_id = video_url.split("=")[-1] if "=" in video_url else video_url.split("/")[-1]
    output_path = os.path.join(output_dir, f"{video_id}.mp4")
    
    # Store video fps
    video_fps = 30
    
    # First, check available formats
    with yt_dlp.YoutubeDL({'quiet': True}) as ydl:
        info = ydl.extract_info(video_url, download=False)
        
        # Check if video formats are available
        has_video = any('vcodec' in f and f['vcodec'] != 'none' for f in info.get('formats', []))
        
        if not has_video:
            print(f"No video formats available for {video_url}, skipping")
            return None, None
        
        # Get video fps (from selected format)
        selected_format = None
        for f in info.get('formats', []):
            if ('height' in f and f['height'] is not None and f['height'] <= max_height and
                'vcodec' in f and f['vcodec'] != 'none'):
                if selected_format is None or (f.get('height', 0) > selected_format.get('height', 0)):
                    selected_format = f
        
        # Get fps from selected format
        if selected_format and 'fps' in selected_format:
            video_fps = selected_format['fps']
        # If fps not found in selected format, try to get directly from info
        elif 'fps' in info:
            video_fps = info['fps']

    # only video, no audio (due to server disk space)
    ydl_opts = {
        'format': f'bestvideo[height<={max_height}][ext=mp4]/bestvideo[height<={max_height}]',  
        'outtmpl': output_path,
        'quiet': False,
        'ignoreerrors': True,
        'nooverwrites': True,
        'noprogress': True,
        'postprocessor_args': {
            'ffmpeg': ['-an'],  # remove audio
        }
    }
    
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([video_url])

    if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
        print(f"Successfully downloaded: {output_path}")
        return output_path, video_fps
    else:
        print(f"Failed to download video: {video_url}")
        return None, None
