import warnings
warnings.filterwarnings("ignore")
import gc
import cv2
import numpy as np
from ultralytics import YOLO
import mediapipe as mp
import os
import shutil
import argparse
from utils.URLTracker import URLTracker
import datetime
from utils.smooth_smplx_params import smooth_smplx_data
from utils.visualization_skel import visualize_smplx_sequence, visualize_smplx_sequence_skel
from utils.cut_videos_hdvila import Cutvideos
from tqdm import tqdm
import time
from utils.search_and_download_video import search_youtube_videos, download_video, get_video_metadata_and_asr, get_projected_bbox, \
    download_thumbnail, ffmpeg_crop_video, ffmpeg_crop_video_new, split_video_if_long, extract_caption_segment, time_str_to_seconds, clean_and_join_asr_text,\
    split_video_into_scenes, get_continuous_bboxes
from utils.wham_hamer_class import wham_hamer_class, kill_all_children
from utils.infer_qwenvl import qwenvl_class
from utils.analyze_results.constant_class import selected_actions
import joblib
import torch
import json
import random
from utils.optimize_body_hand import BodyHandOptimization
from utils.detect_abnormalty import detect_issues
import smplx

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

def setup_seed(seed):
    """ Setup seed for reproducibility """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

from scipy.spatial.transform import Rotation as R

def axis_angle_yup_to_zup(axis_angle, rotate_angle=-90):
    """
    Converts axis-angle rotation from Y-up to Z-up.

    Parameters:
    - axis_angle: (N, 3) numpy array of axis-angle rotations (Y-up)

    Returns:
    - (N, 3) numpy array of axis-angle rotations in Z-up
    """
    axis_angle = np.asarray(axis_angle)
    r = R.from_rotvec(axis_angle)

    # Define rotation to convert from Y-up to Z-up (rotate -90° around X)
    R_yup_to_zup = R.from_euler('x', rotate_angle, degrees=True)

    # Apply: new_rotation = R_align * original_rotation
    r_new = R_yup_to_zup * r  # Apply on the left
    return r_new.as_rotvec()

def zup_to_yup(joint_pos):
    trans_matrix = np.array([[1.0, 0.0, 0.0],
                    [0.0, 0.0, -1.0],
                    [0.0, 1.0, 0.0]])
    pose_seq_np_n = np.dot(joint_pos, trans_matrix)
    return pose_seq_np_n

def yup_to_zup(joint_pos):
    trans_matrix = np.array([[1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.0, -1.0, 0.0]])
    pose_seq_np_n = np.dot(joint_pos, trans_matrix)
    return pose_seq_np_n

class process_video_data:
    def __init__(self, opt):
        if opt.seed_value >= 0:
            setup_seed(opt.seed_value)
        
        self.opt = opt
        os.makedirs(opt.output_dir, exist_ok=True)

        # Initialize models and variables
        if opt.debug or not (opt.skip_filter or opt.text_only or opt.smooth_only or opt.visualization_only or opt.convert_amass):
            mp_pose = mp.solutions.pose
            self.pose = mp_pose.Pose(model_complexity=2, min_detection_confidence=0.5, smooth_landmarks=False)
            self.yolo_model = YOLO("checkpoints/yolov8x.pt", verbose=False)
            self.mp_pose = mp_pose

        # load url tracker
        self.tracker = URLTracker(os.path.join(opt.output_dir, opt.json_file_path), lock_timeout=opt.lock_timeout)
        if opt.debug or opt.text_label or opt.text_only or not (opt.visualization_only or opt.smooth_only or opt.convert_amass):
            self.vlm = qwenvl_class()
        
        if opt.debug or opt.visualization_only or not (opt.filter_only or opt.text_only or opt.smooth_only or opt.convert_amass):
            self.wham_hamer_model = wham_hamer_class(output_pth=opt.output_dir, visualize=False, min_bbox=opt.min_bbox, min_velocity=opt.min_velocity)

        if opt.debug or opt.smooth_only or opt.use_smooth:
            self.body_hand_optimization = BodyHandOptimization()
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.smplx_model = smplx.create(
                "_DATA/data/SMPLX_NEUTRAL.npz", model_type='smplx', gender='neutral', use_face_contour=True,
                num_expression_coeffs=10, device=self.device, use_pca=False, flat_hand_mean=True
            ).to(self.device).eval()
        
    def quick_check_and_download(self, opt, url, tracker, action_label=None):
        # if URL already processed, skip
        if tracker.is_processed(url):
            if opt.debug:
                data = tracker._load_processed_urls()
                del data["default"][url]
                tracker._save_processed_urls(data)
            else:
                print(f"URL already processed: {url}")
                return None, None
        
        # try to reserve URL
        pid = os.getpid()
        if not tracker.reserve_url(url, process_id=pid):
            print(f"Failed to reserve URL: {url}")
            return None, None

        try:
            video_metadata = get_video_metadata_and_asr(url, max_height=opt.max_height, quality_thresh=opt.quality_thresh)
            video_id = url.split("=")[-1] if "=" in url else url.split("/")[-1]
            thumbnail_path = os.path.join(opt.download_dir, f'{video_id}.jpg')
            download_thumbnail(video_metadata['thumbnail'], save_path=thumbnail_path)
            
            self.asr_structured = video_metadata['asr_structured'] if 'asr_structured' in video_metadata else None
            asr_text = clean_and_join_asr_text(self.asr_structured) if 'asr_structured' in video_metadata and len(self.asr_structured) > 0 else None
            
            answers = self.vlm.run_guess(thumbnail_path, video_metadata['title'], video_metadata['tags'], 
                                        video_metadata['categories'], video_metadata['duration_seconds'], 
                                        video_metadata['description'], action_label=action_label, asr=asr_text)
            answers = answers.split('\n')

            os.remove(thumbnail_path)

            video_path, fps = None, None
            if 'yes' in answers[0].lower() and 'yes' in answers[-1].lower():
                video_path, fps = download_video(url, output_dir=opt.download_dir, max_height=opt.max_height)
                metadata = {
                    "processed_at": str(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                    "status": "downloaded",
                    "full-body": answers[0],
                    "interaction": answers[-1],
                }
            else:
                metadata = {
                    "processed_at": str(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                    "status": "quick_check_filtered",
                    "full-body": answers[0],
                    "interaction": answers[-1],
                }
                print(f"filtered during quick check: {url}")

            if action_label is not None:
                metadata["action_label"] = action_label
            if tracker.complete_url(url, metadata=metadata, process_id=pid):
                print(f"Successfully processed URL: {url}")
            else:
                print(f"Failed to mark URL as completed: {url}")
            
            return video_path, fps

        except Exception as e:
            print(f"Error downloading video {url}: {e}")
            metadata = {
                "processed_at": str(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                "status": f"Error downloading video {url}: {e}"
            }
            tracker.complete_url(url, metadata=metadata, process_id=pid)
            return None, None
    
    @torch.no_grad()
    def analyze_video(self, video_path, sample_rate=5, static_threshold=5.0, full_body_ratio_threshold=0.5, visibility_ratio_thresh=0.6, 
                      action=None, asr=None):
        """
        Analyze three features of a video at once: static camera, full-body human figure, and interaction detection
        
        Parameters:
            video_path: Path to the video file
            sample_rate: Process one frame every this many frames
            static_threshold: Motion threshold for determining static camera
            full_body_ratio_threshold: Ratio threshold for determining full-body human figure
        
        Returns:
            (is_static, has_full_body, has_interaction): Tuple of three boolean values
        """
        mp_pose = self.mp_pose
        yolo_model = self.yolo_model
        pose = self.pose
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"unable to open the video: {video_path}")
            raise ValueError(f"unable to open the video: {video_path}")
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count / self.opt.fps < self.opt.min_sequence_length / 30:
            print(f"Frame number less than 60: {video_path}")
            raise ValueError(f"Frame number less than 60: {video_path}")

        width, height = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if width < self.opt.quality_thresh and height < self.opt.quality_thresh:
            print(f"video quality less than {self.opt.quality_thresh}: {video_path}")
            raise ValueError(f"video quality less than {self.opt.quality_thresh}")

        # Initialize statistics variables
        background_movement_scores = []
        full_body_count = 0
        processed_frames = 0
        interaction_detected = False
        is_static = False
        has_full_body = False
        # Initialize optical flow detection
        feature_params = dict(maxCorners=100, qualityLevel=0.3, minDistance=7, blockSize=7)
        lk_params = dict(winSize=(15, 15), maxLevel=2, 
                        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
        
        # Process first frame
        ret, prev_frame = cap.read()

        if not ret:
            cap.release()
            return False, False, False
        
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        prev_corners = cv2.goodFeaturesToTrack(prev_gray, mask=None, **feature_params)
        
        # Create a mask to exclude human regions
        mask = np.ones_like(prev_gray)
        
        frame_idx = 0
        
        # Main loop
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_idx += 1
            # Process every sample_rate frames
            if frame_idx % sample_rate != 0:
                continue
            
            processed_frames += 1
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Use YOLO to detect human regions
            yolo_results = yolo_model(frame, verbose=False)
            boxes = yolo_results[0].boxes.xyxy
            
            # Reset human mask
            mask = np.ones_like(gray)
            
            # Set human regions in mask to 0
            for i, box in enumerate(boxes):
                cls = yolo_results[0].boxes.cls[i].item()
                if cls == 0:  # Human class
                    x1, y1, x2, y2 = box.cpu().numpy().astype(int)
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(mask.shape[1]-1, x2), min(mask.shape[0]-1, y2)
                    if x1 < x2 and y1 < y2:  # Ensure valid region
                        mask[y1:y2, x1:x2] = 0
            
            # 1. Static camera detection - using optical flow
            if prev_corners is not None and len(prev_corners) > 0:
                # Calculate optical flow
                next_corners, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, prev_corners, None, **lk_params)
                
                # Select good points
                good_old = prev_corners[status == 1]
                good_new = next_corners[status == 1]
                
                if len(good_old) > 0 and len(good_new) > 0:
                    # Get mask dimensions
                    mask_height, mask_width = mask.shape[:2]
                    
                    # Calculate optical flow vectors only in background regions
                    background_vectors = []
                    for i, (new, old) in enumerate(zip(good_new, good_old)):
                        x, y = new.ravel()
                        x_old, y_old = old.ravel()
                        
                        # Add boundary check to ensure coordinates are within image bounds
                        if 0 <= int(y) < mask_height and 0 <= int(x) < mask_width:
                            # Only consider points in background regions
                            if mask[int(y), int(x)] > 0:
                                dx, dy = x - x_old, y - y_old
                                background_vectors.append((dx, dy))
                    
                    # If there are enough background feature points
                    if len(background_vectors) > 5:
                        # Calculate consistency of background motion
                        vectors = np.array(background_vectors)
                        mean_vector = np.mean(vectors, axis=0)
                        
                        # Calculate deviation from average vector
                        deviations = np.linalg.norm(vectors - mean_vector, axis=1)
                        mean_deviation = np.mean(deviations)
                        
                        background_movement_scores.append(mean_deviation)
            
            # Update feature points
            prev_gray = gray
            prev_corners = cv2.goodFeaturesToTrack(gray, mask=mask, **feature_params)
            
            # 2. Full-body detection
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pose_results = pose.process(image_rgb)
            
            if pose_results.pose_landmarks:
                # Check if key body parts are visible (ankles and shoulders)
                landmarks = pose_results.pose_landmarks.landmark

                visible_landmarks = 0
                total_landmarks = len(landmarks)
                
                for landmark in landmarks:
                    if landmark.visibility > 0.5:
                        visible_landmarks += 1
                
                visibility_ratio = visible_landmarks / total_landmarks

                # Check if key parts are visible
                ankle_visible = (
                    landmarks[mp_pose.PoseLandmark.LEFT_ANKLE].visibility > 0.5 or
                    landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE].visibility > 0.5
                )

                shoulder_visible = (
                    landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER].visibility > 0.5 or
                    landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER].visibility > 0.5
                )

                hip_visible = (
                    landmarks[mp_pose.PoseLandmark.LEFT_HIP].visibility > 0.5 or
                    landmarks[mp_pose.PoseLandmark.RIGHT_HIP].visibility > 0.5
                )

                # Final condition to define "full body visible"
                if visibility_ratio > visibility_ratio_thresh and ankle_visible and shoulder_visible and hip_visible:
                    full_body_count += 1

            # Calculate results
            if processed_frames >= 300:
                is_static = np.mean(background_movement_scores) < static_threshold if background_movement_scores else False
                has_full_body = (full_body_count / processed_frames) > full_body_ratio_threshold if processed_frames > 0 else False
            if is_static and has_full_body:
                break
        
        cap.release()

        is_static = np.mean(background_movement_scores) < static_threshold if background_movement_scores else False
        has_full_body = (full_body_count / processed_frames) > full_body_ratio_threshold if processed_frames > 0 else False
        if is_static and has_full_body:
            result = self.vlm.run_interaction(video_path, action=action, asr=asr)
            if 'yes' in result.lower():
                interaction_detected = True
            
        print(f"video analysis resutls - static camera: {is_static}, full-body ratio: {full_body_count}/{processed_frames}, interaction: {interaction_detected}")
        
        return is_static, has_full_body, interaction_detected

    @torch.no_grad()
    def post_process(self, results, fps=30, smooth_method='savgol', rot_smooth_method='slerp', 
                    window_size=15, translation_threshold=0.5, orientation_threshold=0.5, 
                    frame_gap_threshold=5, min_sequence_length=30):
        
        new_results = {}
        
        # Process each person
        for person_idx, segment in results.items():
            seq_len = segment['pose'].shape[0]
            
            # Check for discontinuities in translation data
            transl_data = segment['trans_world'] if 'trans_world' in segment else segment['trans']
            
            # Get orientation data (global body rotation)
            # Typically the first 3 values of pose represent global orientation in axis-angle format
            orientation_data = segment['pose_world'][:, :3]
            
            # Get frame IDs if available, otherwise assume sequential frames
            if 'frame_ids' in segment:
                frame_ids = segment['frame_ids']
            else:
                frame_ids = np.arange(seq_len)
            
            # Initialize sequence segments
            segments = []
            current_segment = [0]  # Start with first frame
            
            # Detect discontinuities and split into segments
            for i in range(1, seq_len):
                # Calculate translation difference between consecutive frames
                trans_diff = np.linalg.norm(transl_data[i] - transl_data[i-1])
                
                # Calculate orientation difference between consecutive frames
                r1 = R.from_rotvec(orientation_data[i-1])
                r2 = R.from_rotvec(orientation_data[i])
                relative_rotation = r2 * r1.inv()
                orient_diff = relative_rotation.magnitude()
                
                # Calculate frame gap between consecutive frames
                frame_gap = frame_ids[i] - frame_ids[i-1]
                
                # Check if we need to split based on thresholds
                if (trans_diff > translation_threshold or 
                    orient_diff > orientation_threshold or 
                    frame_gap > frame_gap_threshold):
                    if len(current_segment) / fps >= min_sequence_length / 30:
                        segments.append(current_segment)
                    current_segment = [i]
                else:
                    current_segment.append(i)
                    
            # Add the last segment if it meets minimum length requirement
            if len(current_segment) / fps >= min_sequence_length / 30:
                segments.append(current_segment)
                
            print(f"Person {person_idx}: Found {len(segments)} valid segments")
            
            # Process each segment
            for seg_idx, segment_indices in enumerate(segments):
                # Extract data for this segment
                segment_data = {}
                for key in segment.keys():
                    if key == 'verts':
                        continue
                    elif isinstance(segment[key], np.ndarray) and segment[key].shape[0] == seq_len:
                        segment_data[key] = segment[key][segment_indices]
                    else:
                        segment_data[key] = segment[key]
                
                seg_len = len(segment_indices)
                
                # Adaptively adjust window size based on sequence length
                adaptive_window_size = min(window_size, seg_len // 3 * 2 + 1)
                if adaptive_window_size % 2 == 0:
                    adaptive_window_size -= 1
                if adaptive_window_size < 3:
                    adaptive_window_size = 3
                    
                print(f"Person {person_idx}, Segment {seg_idx}: {seg_len} frames, using smoothing window size: {adaptive_window_size}")

                # run optimization on the segment
                final_pose, _ = self.body_hand_optimization.fit_smpl_multi_frame(segment_data)
                segment_data['pose'] = final_pose
                segment_data['pose_world'][:,3:] = final_pose[:,3:]
                
                # Smooth the segment data
                smoothed_data = smooth_smplx_data(segment_data, method=smooth_method, method_rot=rot_smooth_method,
                                                window_size=adaptive_window_size, fps=fps)
                
                if self.opt.filter_abnormal_data:
                    # remove abnormal frames
                    # Calculate final_velocity even when not filtering
                    tt = lambda x: torch.from_numpy(x).float().to(self.device)
                    batch_size = smoothed_data['pose_world'].shape[0]
                    global_output = self.smplx_model(
                        body_pose=tt(smoothed_data['pose_world'][:, 3:66].reshape(batch_size, 21, 3)), 
                        global_orient=tt(smoothed_data['pose_world'][:, :3].reshape(batch_size, 3)),
                        betas=tt(smoothed_data['betas'].reshape(batch_size, 10)),
                        transl=tt(smoothed_data['trans_world'].reshape(batch_size, 3)),

                        left_hand_pose=tt(smoothed_data['left_hand_pose'].reshape(batch_size, 15, 3)),
                        right_hand_pose=tt(smoothed_data['right_hand_pose'].reshape(batch_size, 15, 3)),

                        expression=tt(np.zeros((batch_size, 10))),
                        jaw_pose=tt(np.zeros((batch_size, 3))),
                        leye_pose=tt(np.zeros((batch_size, 3))),
                        reye_pose=tt(np.zeros((batch_size, 3))),
                    )
                    # calculate smplx offsets
                    joints = global_output.joints.cpu().numpy()[:, :22, :].reshape(batch_size, -1, 3)  # (T, 22, 3)
                    
                    issues, issues_idx = detect_issues(trans=yup_to_zup(smoothed_data['trans_world']).reshape(batch_size, 3), 
                                joints3d=yup_to_zup(joints).reshape(batch_size, -1, 3), 
                                global_orient=axis_angle_yup_to_zup(smoothed_data['pose_world'][:,:3], 90).reshape(batch_size, 3),
                                ignore_sitting=True
                    )
                    
                    # Handle detected issues
                    if len(issues) > 0:
                        # issues_idx is just an integer, not a list, and it indicates the frame index in motion file where issues were detected, not the original video frame index
                        print(f"Person {person_idx}, Segment {seg_idx}: Detected issues: {issues} from {issues_idx} frame, removing them")

                        # Check if we have enough frames before the issue to create a valid segment
                        if issues_idx >= min_sequence_length / 30 * fps:                            
                            # Update smoothed_data to only include valid frames
                            filtered_smoothed_data = {}
                            for key in smoothed_data.keys():
                                if isinstance(smoothed_data[key], np.ndarray) and smoothed_data[key].shape[0] == batch_size:
                                    # Keep only frames before the issue
                                    filtered_smoothed_data[key] = smoothed_data[key][:issues_idx]
                                else:
                                    # For non-sequence data, keep as is
                                    filtered_smoothed_data[key] = smoothed_data[key]
                            
                            # Use the filtered data
                            smoothed_data = filtered_smoothed_data
                            print(f"Person {person_idx}, Segment {seg_idx}: Kept {issues_idx} frames before the issue")
                        else:
                            # If not enough frames before the issue, skip this segment entirely
                            print(f"Person {person_idx}, Segment {seg_idx}: Not enough valid frames before issue ({issues_idx}), skipping segment")
                            continue

                # Store with new key format
                new_key = f"{person_idx}_{seg_idx}"
                new_results[new_key] = smoothed_data
        
        return new_results

    @torch.no_grad()
    def annotate_video(self, results, video_path, output_path, video_name, fps):
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width, height = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        focal_length = (width ** 2 + height ** 2) ** 0.5

        for _id in results.keys():
            new_path = os.path.join(output_path, video_name + f'_{_id}.mp4')
            if 'bboxes' in results[_id]:
                bboxes = get_continuous_bboxes(results[_id]['bboxes'].tolist(), results[_id]['frame_ids'])
            else:
                bboxes = get_projected_bbox(results[_id]['verts'], focal_length=focal_length, 
                                        img_size=(height,width), frame_ids=results[_id]['frame_ids'], flip_y=False)
            if not os.path.exists(new_path) or self.opt.debug:
                # only draw bboxes
                if self.opt.annotation_mode == '0':
                    ffmpeg_crop_video(video_path, new_path, start_time=results[_id]['frame_ids'][0]/fps, 
                                    end_time=(results[_id]['frame_ids'][-1]+1)/fps, target_height=self.opt.max_height, bboxes=bboxes)
                    if os.path.exists(new_path):
                        response = self.vlm.run_caption(new_path)
                # only crop video, use the max bbox size
                elif self.opt.annotation_mode == '1':
                    ffmpeg_crop_video_new(video_path, new_path, start_time=results[_id]['frame_ids'][0]/fps, 
                                    end_time=(results[_id]['frame_ids'][-1]+1)/fps, bboxes=bboxes, extend_size=opt.extend_size, draw_bbox=False)
                    if os.path.exists(new_path):
                        response = self.vlm.run_caption_new(new_path)
                # crop video and draw bboxes, use the max bbox size
                elif self.opt.annotation_mode == '2':
                    ffmpeg_crop_video_new(video_path, new_path, start_time=results[_id]['frame_ids'][0]/fps, 
                                    end_time=(results[_id]['frame_ids'][-1]+1)/fps, bboxes=bboxes, extend_size=opt.extend_size)
                    if os.path.exists(new_path):
                        response = self.vlm.run_caption(new_path)
                # crop video and draw bboxes, use the max bbox position
                elif self.opt.annotation_mode == '3':
                    ffmpeg_crop_video_new(video_path, new_path, start_time=results[_id]['frame_ids'][0]/fps, 
                                    end_time=(results[_id]['frame_ids'][-1]+1)/fps, bboxes=bboxes, extend_size=opt.extend_size, crop_mode='static')
                    if os.path.exists(new_path):
                        response = self.vlm.run_caption(new_path)
                
            # write the output to a text file in the same folder
            output_file = os.path.join(output_path, f'text_{_id}.txt')
            with open(output_file, "w") as f:
                f.write(response)
            print(f"Output written to {output_file}")
            results[_id]['text'] = response
        return results

    @torch.no_grad()
    def run_visualization(self, opt, results, video_path, video_name, title_text=None):
        if opt.visualize_type == 'overlay':
            self.wham_hamer_model.visualization(results, video_path, os.path.join(opt.output_dir, video_name), 'final.mp4', title_text=title_text)
        else:
            for _id in results.keys():
                batch_size = results[_id]['pose'].shape[0]

                results[_id]['body_pose'] = results[_id]['pose_world'][:, 3:66].reshape(batch_size, 21, 3)
                results[_id]['global_orient'] = results[_id]['pose_world'][:, :3].reshape(batch_size, 3)
                results[_id]['betas'] = results[_id]['betas'].reshape(batch_size, 10)
                results[_id]['transl'] = results[_id]['trans_world'].reshape(batch_size, 3)
                results[_id]['left_hand_pose'] = results[_id]['left_hand_pose'].reshape(batch_size, 15, 3)
                results[_id]['right_hand_pose'] = results[_id]['right_hand_pose'].reshape(batch_size, 15, 3)

                results[_id]['expression'] = np.zeros((batch_size, 10))
                results[_id]['jaw_pose'] = np.zeros((batch_size, 3))
                results[_id]['leye_pose'] = np.zeros((batch_size, 3))
                results[_id]['reye_pose'] = np.zeros((batch_size, 3))
                
                if opt.visualize_type == 'skelton':
                    visualize_smplx_sequence_skel(results[_id], model_path='_DATA/data/SMPLX_NEUTRAL.npz', 
                                                output_path=os.path.join(opt.output_dir, video_name, f'final_{_id}_skel.mp4'), fps=opt.fps)
                elif opt.visualize_type == "mesh":
                    visualize_smplx_sequence(results[_id], model_path='_DATA/data/SMPLX_NEUTRAL.npz', 
                                                output_path=os.path.join(opt.output_dir, video_name, f'final_{_id}_mesh.mp4'), fps=opt.fps)
                else:
                    pass

    @torch.no_grad()
    def analyze_and_extract_body(self, video_path, opt, url=None, tracker=None, action=None, asr=None):
        # if URL already processed, skip
        if tracker.is_processed(url):
            if opt.debug:
                data = tracker._load_processed_urls()
                del data["default"][url]
                tracker._save_processed_urls(data)
            else:
                print(f"URL already processed: {url}")
                return
        
        # try to reserve URL
        pid = os.getpid()
        if not tracker.reserve_url(url, process_id=pid):
            print(f"Failed to reserve URL: {url}")
            return

        seq_name = os.path.basename(video_path)
        video_name = os.path.splitext(seq_name)[0]
        try:
            start_time = time.time()
            if not opt.skip_filter or opt.debug:
                is_static, has_full_body, interaction_detected = self.analyze_video(video_path, 
                            sample_rate=opt.sample_rate, static_threshold=opt.static_threshold, 
                            full_body_ratio_threshold=opt.full_body_ratio_threshold, visibility_ratio_thresh=opt.visibility_ratio,
                            action=action, asr=asr)
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            else:
                is_static, has_full_body, interaction_detected = True, True, True

            if not opt.filter_only or opt.debug:
                if is_static and has_full_body and interaction_detected:
                    print(f"Video {url} meets requirements.")
                    
                    results, _, _ = self.wham_hamer_model.run(video_path)
                    
                    gc.collect()
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    
                    if opt.use_smooth or opt.debug:
                        results = self.post_process(results, fps=opt.fps, smooth_method=opt.smooth_method, 
                                            rot_smooth_method=opt.rot_smooth_method, window_size=opt.window_size,
                                            translation_threshold=opt.translation_threshold, frame_gap_threshold=opt.frame_gap_threshold, 
                                            min_sequence_length=opt.min_sequence_length)
                    if opt.text_label or opt.debug:
                        results = self.annotate_video(results, video_path, os.path.join(opt.output_dir, video_name), video_name, opt.fps)
                        gc.collect()
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats()

                    if len(results) > 0:
                        joblib.dump(results, os.path.join(opt.output_dir, video_name, 'final_pose.pkl'))
                    else:
                        print('empty results')
                    
                    end_time = time.time()  
                    process_time = end_time - start_time  
                    if opt.visualize or opt.debug:
                        self.run_visualization(opt, results, video_path, video_name, title_text="Process_time: {:.2f}s".format(process_time))
                    
                else:
                    end_time = time.time()  
                    process_time = end_time - start_time  
                    print(f"Video {url} does not meet requirements.")
                    # remove the original video file
                    if not opt.debug and opt.remove_ori_video:
                        os.remove(video_path)

                # processed, mark the URL as completed
                metadata = {
                    "processed_at": str(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                    "is_static": str(is_static),
                    "has_full_body": str(has_full_body),
                    "interaction_detected": str(interaction_detected),
                    "status": "success",
                    "process_time": str(process_time),
                }
            else:
                end_time = time.time()  
                process_time = end_time - start_time 
                if is_static and has_full_body and interaction_detected:
                    metadata = {
                        "processed_at": str(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                        "is_static": str(is_static),
                        "has_full_body": str(has_full_body),
                        "interaction_detected": str(interaction_detected),
                        "status": "filter_only",
                        "process_time": str(process_time),
                    }
                else:
                    metadata = {
                        "processed_at": str(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                        "is_static": str(is_static),
                        "has_full_body": str(has_full_body),
                        "interaction_detected": str(interaction_detected),
                        "status": "success",
                        "process_time": str(process_time),
                    }
                    if not opt.debug and opt.remove_ori_video:
                        os.remove(video_path)

            if tracker.complete_url(url, metadata=metadata, process_id=pid):
                print(f"Successfully processed URL: {url}")
            else:
                print(f"Failed to mark URL as completed: {url}")
        
        except Exception as e:
                print(f"Error processing URL {url}: {e}")
                metadata = {
                    "processed_at": str(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                    "status": f"Error: {e}"
                }
                tracker.complete_url(url, metadata=metadata, process_id=pid)
                output_path = os.path.join(opt.output_dir, video_name)
                if os.path.exists(output_path) and not opt.debug:
                    shutil.rmtree(output_path)


    def main_process(self):
        opt = self.opt
        tracker = self.tracker
        # Main pipeline starts here

        # Case 0: Convert to AMASS format
        if opt.convert_amass:
            error_log_path = os.path.join(opt.output_dir, 'error_log.txt')
            for root, _, files in os.walk(opt.input_video_folder):
                for file in files:
                    if file != 'final_pose.pkl':
                        continue
                    try:
                        path = os.path.join(root, file)
                        folder = os.path.basename(os.path.dirname(path))  # '_e4ZNvAJmGw.9'
                        parent_folder = os.path.basename(os.path.dirname(os.path.dirname(path)))  # 'output_hdvila'
                        data = joblib.load(path)
                        for name in data:
                            output_file = os.path.join(opt.output_dir, f"{parent_folder.replace('output_', '')}_{folder}_{name}.npz")
                            if os.path.exists(output_file) and not opt.debug:
                                continue
                            if data[name]['text'] is None or len(data[name]['text']) < 3:
                                print(f"Skip {path} {name} due to empty text annotation.")
                                continue
                            seq_len = data[name]['pose_world'].shape[0]
                            new_pose = np.zeros((seq_len, 165))
                            new_pose[:,:66] = data[name]['pose_world'][:,:66]
                            new_pose[:,75:120] = data[name]['left_hand_pose']
                            new_pose[:,120:165] = data[name]['right_hand_pose']
                            new_pose[:,:3] = axis_angle_yup_to_zup(new_pose[:,:3], 90)
                            np.savez(output_file, poses=new_pose, trans=yup_to_zup(data[name]['trans_world']),
                                    betas=data[name]['betas'][0], num_betas=10, gender='neutral', 
                                    mocap_frame_rate=round(data[name]['fps']), text=data[name]['text'])

                    except Exception as e:
                        print(f"ERROR processing {path}: {e}")
                        with open(error_log_path, 'a') as f:
                            f.write(f"{path}\n")
                        continue
        
        # Case 1: Input is from a video file or a folder of videos
        elif opt.input_video_path is not None or opt.input_video_folder is not None:
            if opt.input_video_path is not None:
                video_files = [opt.input_video_path]
            elif opt.input_video_folder is not None:
                # Collect all video files with specific extensions from the folder
                video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm'}
                video_files = []
                for root, _, files in os.walk(opt.input_video_folder):
                    for file in files:
                        if os.path.splitext(file)[1].lower() in video_extensions:
                            video_files.append(os.path.join(root, file))
            else:
                pass
            
            random.shuffle(video_files)
            # Process each video file
            for video_file in tqdm(video_files):
                video_dir = os.path.dirname(video_file)
                seq_name = os.path.basename(video_file)
                video_name = os.path.splitext(seq_name)[0]

                try:
                    cap = cv2.VideoCapture(video_file)
                    if not cap.isOpened():
                        raise ValueError("Cannot open video file.")
                    opt.fps = cap.get(cv2.CAP_PROP_FPS)

                    width, height = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                    if width < self.opt.quality_thresh and height < self.opt.quality_thresh:
                        print(f"video quality less than {self.opt.quality_thresh}: {video_path}")
                        raise ValueError(f"video quality less than {self.opt.quality_thresh}")
                except:
                    print('Cannot get video fps, use default fps: 30.')
        
                # Case: Only visualization or only text annotation or only smooth
                if opt.visualization_only or opt.text_only or opt.smooth_only:
                    output_path = os.path.join(opt.output_dir, video_name)
                    
                    # Run smooth if needed
                    if opt.smooth_only and os.path.exists(os.path.join(output_path, 'wham_output.pkl')) and not os.path.exists(os.path.join(output_path, 'final_pose.pkl')):
                        try:
                            results = joblib.load(os.path.join(output_path, 'wham_output.pkl'))
                            results = self.post_process(results, fps=opt.fps, smooth_method=opt.smooth_method, 
                                            rot_smooth_method=opt.rot_smooth_method, window_size=opt.window_size,
                                            translation_threshold=opt.translation_threshold, frame_gap_threshold=opt.frame_gap_threshold, 
                                            min_sequence_length=opt.min_sequence_length)
                            if len(results) > 0:
                                joblib.dump(results, os.path.join(output_path, 'final_pose.pkl'))
                            else:
                                print('empty results')

                        except Exception as e:
                            print(f"Error smooth file {output_path}: {e}")
                            continue

                    if (opt.visualization_only or opt.text_only) and os.path.exists(os.path.join(output_path, 'final_pose.pkl')):
                        results = joblib.load(os.path.join(output_path, 'final_pose.pkl'))
                        # Run text annotation if needed
                        if opt.text_only and not any(f.startswith('text') and f.endswith('.txt') for f in os.listdir(output_path)):
                            try:
                                results = self.annotate_video(results, video_file, output_path, video_name, opt.fps)
                                joblib.dump(results, os.path.join(output_path, 'final_pose.pkl'))
                            except Exception as e:
                                print(f"Error annotate file {output_path}: {e}")
                                continue
                        # Run visualization if needed
                        if opt.visualization_only and not os.path.exists(os.path.join(output_path, 'final.mp4')):
                            try:
                                self.run_visualization(opt, results, video_file, video_name)
                            except Exception as e:
                                print(f"Error visualize file {output_path}: {e}")
                                continue
                
                else:
                    # Split long videos into segments before processing
                    if tracker.is_processed(video_file) or tracker.is_processed(video_file.replace('_crop', '')):
                        if opt.debug:
                            data = tracker._load_processed_urls()
                            if video_file in data["default"]:
                                del data["default"][video_file]
                            if video_file.replace('_crop', '') in data["default"]:
                                del data["default"][video_file.replace('_crop', '')]
                            tracker._save_processed_urls(data)
                        else:
                            print(f"URL already processed: {video_file}")
                            continue
                    try:
                        # split, rescale and change fps to 30
                        croped_video_list, time_span_list = split_video_into_scenes(video_file, threshold=27.0, target_height=opt.max_height, 
                                                                                         min_scene_length=opt.min_duration, max_scene_length=opt.max_seg_len,
                                                                                         quality_thresh=opt.quality_thresh, output_fps=30)
                        opt.fps = 30
                    except Exception as e:
                        print(f"Error split file {video_file}: {e}")
                        metadata = {
                            "processed_at": str(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                            "status": f"Error: {e}"
                        }
                        tracker.complete_url(video_file, metadata=metadata, process_id=os.getpid())
                        continue
                    for croped_video, time_span in zip(croped_video_list, time_span_list):
                        self.analyze_and_extract_body(croped_video, opt, url=croped_video, tracker=tracker)

        # Case 2: Input is from HD-VILA dataset metadata
        elif opt.input_hdvila_path is not None:
            cvd = Cutvideos(opt.input_hdvila_path, opt.download_dir)
            random.shuffle(cvd.metas)
            for v in tqdm(cvd.metas):
                url = v['url']
                # Concatenate captions for the whole video
                caption_list = [vv['caption'] for vv in v['clip'] if 'caption' in vv]
                # remove repetition
                seen = set()
                unique_captions = []
                for cap in caption_list:
                    if cap not in seen:
                        unique_captions.append(cap)
                        seen.add(cap)
                caption = '. '.join(unique_captions) if unique_captions else None

                # Download the video and check FPS
                video_path, fps = self.quick_check_and_download(opt, url, tracker=tracker, action_label=caption)
                if video_path is None:
                    print(f"Skipping analysis for {url}")
                    continue
                
                # Extract clips from full video
                result = cvd.extract_clips(v)
                if fps is not None:
                    opt.fps = fps

                # Process each clip
                for i, video in enumerate(result):
                    video_path = os.path.join(opt.download_dir, video)
                    seq_name = os.path.basename(video_path)
                    video_name = os.path.splitext(seq_name)[0]
                    clip_caption = caption_list[i] if len(caption_list) > 0 else None
                    offset_time = time_str_to_seconds(v['clip'][i]['span'][0])

                    try:
                        # split, rescale and change fps to 30
                        croped_video_list, time_span_list = split_video_into_scenes(video_path, threshold=27.0, target_height=opt.max_height, 
                                                                                         min_scene_length=opt.min_duration, max_scene_length=opt.max_seg_len,
                                                                                         quality_thresh=opt.quality_thresh, output_fps=30)
                        opt.fps = 30
                        for croped_video, time_span in zip(croped_video_list, time_span_list):
                            start_time, end_time = time_span
                            asr_clip = extract_caption_segment(self.asr_structured, start_time + offset_time, end_time + offset_time)
                            asr_clip_text = clean_and_join_asr_text(asr_clip)
                            self.analyze_and_extract_body(croped_video, opt, url=croped_video, tracker=tracker,
                                                        action=clip_caption, asr=asr_clip_text)
                    except Exception as e:
                        print(f"Error split file {video_path}: {e}")
                        metadata = {
                            "processed_at": str(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                            "status": f"Error: {e}"
                        }
                        tracker.complete_url(video_path, metadata=metadata, process_id=os.getpid())
                        continue

        # Case 3: Input is from Kinetics dataset JSON
        elif opt.input_kinetics_path is not None:
            with open(opt.input_kinetics_path, 'r') as file:
                cvd = json.load(file)
            items = list(cvd.items())
            random.shuffle(items)
            cvd = dict(items)
            for v in tqdm(cvd.values()):
                if opt.filter_label:
                    action_label=v["annotations"]['label']
                    if action_label not in selected_actions:
                        continue
                
                url = v['url']
                video_path, fps = self.quick_check_and_download(opt, url, tracker=tracker, action_label=v["annotations"]['label'])
                if video_path is None:
                    print(f"Skipping analysis for {url}")
                    continue

                seq_name = os.path.basename(video_path)
                video_name = os.path.splitext(seq_name)[0]

                # Crop the video to the annotated segment
                try:
                    if opt.crop_kinetic_video:
                        new_path = os.path.join(opt.download_dir, video_name + f'_crop.mp4')
                        crop_start_time, crop_end_time = v["annotations"]['segment'][0], v["annotations"]['segment'][1]
                        ffmpeg_crop_video(video_path, new_path, crop_start_time, crop_end_time,
                                        target_height=opt.max_height)
                        os.remove(video_path)
                    else:
                        new_path = video_path
                        crop_start_time = 0

                    if fps is not None:
                        opt.fps = fps

                    # split, rescale and change fps to 30
                    croped_video_list, time_span_list = split_video_into_scenes(new_path, threshold=27.0, target_height=opt.max_height, 
                                                                                         min_scene_length=opt.min_duration, max_scene_length=opt.max_seg_len,
                                                                                         quality_thresh=opt.quality_thresh, output_fps=30)
                    opt.fps = 30
                    for croped_video, time_span in zip(croped_video_list, time_span_list):
                        start_time, end_time = time_span
                        asr_clip = extract_caption_segment(self.asr_structured, crop_start_time+start_time, crop_start_time+end_time)
                        asr_clip_text = clean_and_join_asr_text(asr_clip)
                        self.analyze_and_extract_body(croped_video, opt, url=croped_video, tracker=tracker,
                                                    action=v["annotations"]['label'], asr=asr_clip_text)
                except Exception as e:
                    print(f"Error split file {new_path}: {e}")
                    metadata = {
                        "processed_at": str(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                        "status": f"Error: {e}"
                    }
                    tracker.complete_url(new_path, metadata=metadata, process_id=os.getpid())
                    continue

        # Case 4: Input is a single URL or a query for online video search (e.g., YouTube)
        else:
            if opt.input_video_url is not None:
                video_urls = [opt.input_video_url]
            else:
                query = opt.query
                video_urls = search_youtube_videos(query, max_results=opt.max_query_result_num,
                                                min_duration=opt.min_duration, max_duration=opt.max_duration)

            for url in video_urls:
                video_path, fps = self.quick_check_and_download(opt, url, tracker=tracker)
                if fps is not None:
                    opt.fps = fps
                if video_path is None:
                    print(f"Skipping analysis for {url}")
                    continue

                seq_name = os.path.basename(video_path)
                video_name = os.path.splitext(seq_name)[0]

                try:
                    # split, rescale and change fps to 30
                    croped_video_list, time_span_list = split_video_into_scenes(video_path, threshold=27.0, target_height=opt.max_height, 
                                                                                         min_scene_length=opt.min_duration, max_scene_length=opt.max_seg_len,
                                                                                         quality_thresh=opt.quality_thresh, output_fps=30)
                    opt.fps = 30
                    for croped_video, time_span in zip(croped_video_list, time_span_list):
                        start_time, end_time = time_span
                        asr_clip = extract_caption_segment(self.asr_structured, start_time, end_time)
                        asr_clip_text = clean_and_join_asr_text(asr_clip)
                        self.analyze_and_extract_body(croped_video, opt, url=croped_video, tracker=tracker,
                                                    asr=asr_clip_text)
                except Exception as e:
                    print(f"Error split file {video_path}: {e}")
                    metadata = {
                        "processed_at": str(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                        "status": f"Error: {e}"
                    }
                    tracker.complete_url(video_path, metadata=metadata, process_id=os.getpid())
                    continue
        
        kill_all_children()

def parse_opt():
    parser = argparse.ArgumentParser()

    parser.add_argument("--seed_value", type=int, default=-1, help='set random seed')

    # different input types
    parser.add_argument('--input_video_url', type=str, default=None, 
                        help='for manualy found videos: if input video url is provided, skip the search and download')
    parser.add_argument('--input_video_path', type=str, default=None, 
                        help='for manualy found videos: if input video path is provided, skip the search and download')
    parser.add_argument('--input_video_folder', type=str, default=None, 
                        help='for manualy found videos: if input video folder is provided, skip the search and download')
    parser.add_argument('--input_hdvila_path', type=str, default=None, help='for hdvila datasets')
    parser.add_argument('--input_kinetics_path', type=str, default=None, help='for kinetics datasets')
    
    # output path
    parser.add_argument('--download_dir', type=str, default='output', help='output for download videos')
    parser.add_argument('--output_dir', type=str, default='output', help='output for final results')
    
    # some processing options
    parser.add_argument("--debug", action="store_true", 
                        help='run all function and store all intermediate results, but will remove all the logs stored before')
    
    parser.add_argument("--convert_amass", action="store_true", 
                        help='convert results to amass format')
    
    parser.add_argument("--use_smooth", action="store_true", help='post smooth the results')
    parser.add_argument("--smooth_only", action="store_true", help='only smooth the results')

    parser.add_argument("--annotation_mode", type=str, default="3",
                    choices=["0", "1", "2", '3'], help='annotate video with text')
    parser.add_argument("--extend_size", type=float, default=1.1, help='scale bbox to this extend_size when cropping according to the bbox')
    parser.add_argument("--text_label", action="store_true", help='annotate video with text')
    parser.add_argument('--text_only', action="store_true", help='only do annotation')
    
    parser.add_argument("--visualize", action="store_true", help='visualize results')
    parser.add_argument("--visualize_type", type=str, default='overlay',
                    choices=["overlay", "skelton", "mesh"], help='visualize types')
    parser.add_argument('--visualization_only', action="store_true", help='only do visualization')
    
    parser.add_argument("--filter_only", action="store_true", help='only filter videos without pose estimation')
    parser.add_argument("--skip_filter", action="store_true", help='skip filter videos')
    
    parser.add_argument("--remove_ori_video", action="store_true", help='remove original video to save disk memory')

    # for kinetics datasets
    parser.add_argument("--crop_kinetic_video", action="store_true", help='whether to crop according to kinetics label')
    parser.add_argument("--filter_label", action="store_true", help='whether to crop according to kinetics label')
    
    # parameters for log
    parser.add_argument('--json_file_path', type=str, default='url.log', help='used to log all processed url, to avoid repetition')
    parser.add_argument("--lock_timeout", type=int, default=120, help='lock_timeout')
    
    # parameters for query and downloading videos
    parser.add_argument('--query', type=str, default="full-body interaction static camera", help='input query')
    parser.add_argument("--max_query_result_num", type=int, default=1, help='max_query_result_num')
    parser.add_argument("--max_height", type=int, default=720, help='download video max resolution')
    parser.add_argument("--quality_thresh", type=int, default=360, help='smaller edge threshold')
    parser.add_argument("--min_duration", type=int, default=4, help='min youtube video duration in seconds')
    parser.add_argument("--max_duration", type=int, default=20*60, help='max youtube video duration in seconds')
    parser.add_argument("--max_seg_len", type=int, default=30, help='max video clip in seconds')
    parser.add_argument("--fps", type=int, default=30, help='default video fps')

    # parameters for estimation
    parser.add_argument("--min_bbox", type=float, default=5000, help='filter out small min_bbox')
    parser.add_argument("--min_velocity", type=float, default=0.025, help='filter out small velocity')
    parser.add_argument("--filter_abnormal_data", action="store_true", help='whether to filter abnormal data')

    # pre process: check static, full body etc.
    parser.add_argument("--sample_rate", type=int, default=10, help='sample rate for pre-filtering')
    parser.add_argument("--static_threshold", type=float, default=100.0, help='statics threshold for background')
    parser.add_argument("--full_body_ratio_threshold", type=float, default=0.2, help='threshold to check full-body')
    parser.add_argument("--visibility_ratio", type=float, default=0.6, help='joint visibility ratio')
    
    # pose-process: split segment
    parser.add_argument("--frame_gap_threshold", type=int, default=10, help='split with frame_gap_threshold')
    parser.add_argument("--min_sequence_length", type=int, default=60, help='filter noise with min_sequence_length')
    parser.add_argument("--translation_threshold", type=float, default=0.3, help='split with translation_threshold')
    parser.add_argument("--orientation_threshold", type=float, default=0.5, help='split with orientation_threshold')

    # pose-process: smooth parameters
    parser.add_argument('--smooth_method', type=str, default="savgol",
                    choices=["savgol", "gaussian", "moving_average"], help='smooth method for translation')
    parser.add_argument('--rot_smooth_method', type=str, default="slerp",
                    choices=["slerp", "logmap", "savgol"], help='smooth method for rotation')
    parser.add_argument("--window_size", type=int, default=5, help='smooth window size')

    opt = parser.parse_args()
    return opt

if __name__ == "__main__":
    opt = parse_opt()

    # main(opt)
    test = process_video_data(opt)
    test.main_process()