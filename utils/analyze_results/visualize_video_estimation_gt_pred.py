import os
import numpy as np
import joblib
import yaml
from scipy.spatial.transform import Rotation as R
from lib.vis.run_vis import run_vis_video_overlay_gt_pred
import smplx
import torch
from tqdm import tqdm
import argparse
import json
import collections
from datetime import datetime
from utils.detect_abnormalty import detect_issues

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


def check_file_modification_time(file_path, start_date=None, end_date=None):
    """
    Check if file modification time is within the specified date range.
    
    Args:
        file_path (str): Path to the file
        start_date (str): Start date in YYYY-MM-DD format
        end_date (str): End date in YYYY-MM-DD format
        
    Returns:
        bool: True if file modification time is within range, False otherwise
    """
    if start_date is None and end_date is None:
        return True
    
    try:
        # Get file modification time
        mod_time = os.path.getmtime(file_path)
        mod_datetime = datetime.fromtimestamp(mod_time)
        
        # Parse date strings
        if start_date:
            start_datetime = datetime.strptime(start_date, '%Y-%m-%d')
            if mod_datetime < start_datetime:
                return False
        
        if end_date:
            end_datetime = datetime.strptime(end_date, '%Y-%m-%d')
            # Add 23:59:59 to end date to include the entire day
            end_datetime = end_datetime.replace(hour=23, minute=59, second=59)
            if mod_datetime > end_datetime:
                return False
        
        return True
    except Exception as e:
        print(f"Error checking modification time for {file_path}: {e}")
        return True  # Default to True if there's an error

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=str, default="all", choices=["all", "train", "val", "test"])
    parser.add_argument("--amass_root", type=str, default="/home/yangsong.zhang/ProtoMotions/our_data_amass_filter")
    parser.add_argument("--smplx_path", type=str, default="_DATA/data/SMPLX_NEUTRAL.npz")
    parser.add_argument("--output_base", type=str, default="/home/yangsong.zhang/ProtoMotions/outputs")
    parser.add_argument("--video_bases", nargs="+", default=[
        "video_datasets/kinetics", "video_datasets/HD-VILA", 
        "video_datasets/online_video_data", "video_datasets/Charades"
    ])
    parser.add_argument("--output_dirs", nargs="+", default=[
        "video_datasets/output_kinetics", "video_datasets/output_hdvila", 
        "video_datasets/output_online_video", "video_datasets/output_Charades"
    ])
    parser.add_argument("--masked_dirs", nargs="+", default=[
        "kinetics-smpl", "hdvila-smpl", "online_video-smpl", "Charades-smpl"
    ])
    parser.add_argument("--success_threshold", type=float, default=0.5)
    parser.add_argument("--output_video_folder", type=str, default="video_datasets/video_overlay_gt_pred")
    parser.add_argument("--success_fail_split", type=str, default="all", choices=["all", "success", "fail"])
    parser.add_argument("--visualize", action="store_true", help='visualize the results')
    parser.add_argument("--only_filtered", action="store_true", help='keep the filtered results only')
    parser.add_argument("--use_prediction", action="store_true", help='use maskedmimic prediction for visualization')
    parser.add_argument("--ignore_sitting", action="store_true", help='ignore sitting action when analyzing results')
    parser.add_argument("--filter_abnormal", action="store_true", help='filter out abnormal results')
    parser.add_argument("--action_object_statistics", action="store_true", help='load and count action and object statistics from action_object_class.json')

    parser.add_argument("--bbox_threshold", type=float, default=0, help='bbox threshold for filtering out small bboxes. 5000')
    parser.add_argument("--velocity_threshold", type=float, default=0, help='velocity threshold for filtering out static person. 0.02')
    parser.add_argument("--start_date", type=str, default=None, help='start date for file modification time filter (YYYY-MM-DD), e.g., 2024-01-01')
    parser.add_argument("--end_date", type=str, default=None, help='end date for file modification time filter (YYYY-MM-DD), e.g., 2025-12-31')
    return parser.parse_args()


def main(args):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    smplx_model = smplx.create(
        args.smplx_path, model_type='smplx', gender='neutral', use_face_contour=True,
        num_expression_coeffs=10, device=device, use_pca=False, flat_hand_mean=True
    ).to(device).eval()

    os.makedirs(args.output_video_folder, exist_ok=True)
    
    # Initialize variables for maskedmimic if needed
    maskedmimic_dict = {}
    maskedmimic_output_folder = ""
    failed_motion_ids = set()
    motion_errors = {}  # Dictionary to store motion errors
    
    if args.use_prediction:
        # Load AMASS motion YAML
        maskedmimic_file = os.path.join(args.amass_root, f'merged_data_amass_smpl_{args.split}_final_new_filter_abnormal.yaml')
        maskedmimic_output_folder = os.path.join(args.output_base, f'full_body_merged_final_merged_new_{args.success_threshold}_{args.split}')

        # Load the AMASS motion list from the YAML file
        with open(maskedmimic_file, "r") as f:
            amass_motion_list = yaml.load(f, Loader=yaml.SafeLoader)["motions"]

        # read the failed motions list, each line is a motion id
        maskedmimic_output_failed_file = os.path.join(args.output_base, f'full_body_merged_final_merged_new_{args.success_threshold}_{args.split}', 'failed_motions_0.txt')
        with open(maskedmimic_output_failed_file, "r") as f:
            failed_motion_ids = [int(line.strip()) for line in f.readlines()]
        failed_motion_ids = set(failed_motion_ids)

        # Load motion errors from the error file
        motion_error_file = os.path.join(args.output_base, f'full_body_merged_final_merged_new_{args.success_threshold}_{args.split}', 'all_motions_with_gt_err_max_0.txt')
        if os.path.exists(motion_error_file):
            with open(motion_error_file, "r") as f:
                for line in f.readlines():
                    line = line.strip()
                    if line and ':' in line:
                        motion_id_str, error_str = line.split(':', 1)
                        try:
                            motion_id = int(motion_id_str)
                            error_val = float(error_str)
                            motion_errors[motion_id] = error_val
                        except ValueError:
                            print(f"Warning: Could not parse error line: {line}")
        else:
            print(f"Warning: Motion error file not found: {motion_error_file}")

        # Create a dictionary mapping file names to indices
        maskedmimic_dict = {
            motion["file"]: motion["idx"]
            for motion in amass_motion_list if args.success_fail_split == 'all' or (args.success_fail_split == 'fail' and motion["idx"] in failed_motion_ids) \
                or (args.success_fail_split == 'success' and motion["idx"] not in failed_motion_ids)
        }

    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm'}

    # output failed motion analysis json file
    output_analysis_name = f'{args.success_fail_split}_motion_analysis_{args.split}.json'

    if args.action_object_statistics:
        output_failed_analysis_file = os.path.join(args.output_video_folder, output_analysis_name)
        output_failed_analysis = {
            "action": collections.defaultdict(int),
            "object": collections.defaultdict(int),
        }
        
        # Add success rate tracking dictionaries (only when use_prediction is True)
        if args.use_prediction:
            output_failed_analysis["action_success_rate"] = collections.defaultdict(lambda: {"total": 0, "success": 0})
            output_failed_analysis["object_success_rate"] = collections.defaultdict(lambda: {"total": 0, "success": 0})

    # List to store filtered files when only_filtered is True
    filtered_files = []

    total_remaining_videos = 0

    # Process each video folder
    for input_folder, output_folder, masked_folder in zip(args.video_bases, args.output_dirs, args.masked_dirs):
        video_files = [
            os.path.join(root, file)
            for root, _, files in os.walk(input_folder)
            for file in files if os.path.splitext(file)[1].lower() in video_extensions
        ]

        # load action_object_class.json file
        if args.action_object_statistics:
            action_object_class_file = os.path.join(output_folder, 'action_object_class.json')
            if not os.path.exists(action_object_class_file):
                print(f"Action object class file not found: {action_object_class_file}")
                continue
            with open(action_object_class_file, 'r') as f:
                action_object_class = json.load(f)

        for video_file in tqdm(video_files, desc=f"Processing {input_folder}"):
            video_name = os.path.splitext(os.path.basename(video_file))[0]
            output_path = os.path.join(output_folder, video_name)
            final_pose_path = os.path.join(output_path, 'final_pose.pkl')
            if not os.path.exists(final_pose_path):
                continue
            
            check_flag = check_file_modification_time(final_pose_path, args.start_date, args.end_date)
            if not check_flag:
                print(f"Skipping {final_pose_path} due to modification time filter.")
                continue
            
            results = joblib.load(final_pose_path)

            folder = os.path.basename(os.path.dirname(final_pose_path))
            parent_folder = os.path.basename(os.path.dirname(os.path.dirname(final_pose_path)))

            for name in results:
                filter_flag = False
                
                # Always calculate bbox size
                x1 = results[name]['bboxes'][:, 0]
                y1 = results[name]['bboxes'][:, 1]
                x2 = results[name]['bboxes'][:, 2]
                y2 = results[name]['bboxes'][:, 3]
                box_width = (x2 - x1).max()
                box_height = (y2 - y1).max()
                bbox_size = box_width * box_height

                # Check bbox threshold for filtering
                if args.bbox_threshold > 0 and bbox_size < args.bbox_threshold:
                    filter_flag = True

                # Only check maskedmimic prediction if use_prediction is enabled
                new_data = None
                motion_idx = None
                current_motion_error = None
                if args.use_prediction:
                    output_file = os.path.join(
                        args.amass_root, masked_folder,
                        f"{parent_folder.replace('output_', '')}_{folder}_{name}.npy"
                        .replace("-", "_").replace(" ", "_").replace("(", "_").replace(")", "_")
                    )

                    if output_file not in maskedmimic_dict:
                        continue
                    
                    idx = maskedmimic_dict[output_file]
                    motion_idx = idx  # Store the motion index for success rate calculation
                    
                    # Get the error for this motion
                    current_motion_error = motion_errors.get(idx, None)
                    
                    prediction_path = os.path.join(maskedmimic_output_folder, f'trajectory_pose_aa_{idx}_0.npz')

                    if not os.path.exists(prediction_path):
                        continue    
                    
                    prediction = np.load(prediction_path)

                    pose = prediction['pose'].copy()      # shape: (1, T, 72) in axis-angle
                    trans = prediction['trans'].copy()    # shape: (1, T, 3)

                    pose[:, :, :3] = axis_angle_yup_to_zup(pose[:, :, :3].reshape(-1, 3), -90).reshape(1, -1, 3)
                    trans[:] = zup_to_yup(trans.reshape(-1, 3)).reshape(1, -1, 3)
                    
                    new_data = {key: prediction[key] for key in prediction.files}
                    new_data['pose'] = pose
                    new_data['trans'] = trans

                output_path_video = os.path.join(args.output_video_folder, f"{output_folder.replace('video_datasets/output_','')}_{video_name}_{name}")
                
                # Always calculate velocity
                final_velocity = None
                
                # Calculate final_velocity even when not filtering
                tt = lambda x: torch.from_numpy(x).float().to(device)
                batch_size = results[name]['pose_world'].shape[0]
                global_output = smplx_model(
                    body_pose=tt(results[name]['pose_world'][:, 3:66].reshape(batch_size, 21, 3)), 
                    global_orient=tt(results[name]['pose_world'][:, :3].reshape(batch_size, 3)),
                    betas=tt(results[name]['betas'].reshape(batch_size, 10)),
                    transl=tt(results[name]['trans_world'].reshape(batch_size, 3)),

                    left_hand_pose=tt(results[name]['left_hand_pose'].reshape(batch_size, 15, 3)),
                    right_hand_pose=tt(results[name]['right_hand_pose'].reshape(batch_size, 15, 3)),

                    expression=tt(np.zeros((batch_size, 10))),
                    jaw_pose=tt(np.zeros((batch_size, 3))),
                    leye_pose=tt(np.zeros((batch_size, 3))),
                    reye_pose=tt(np.zeros((batch_size, 3))),
                )
                # calculate smplx offsets
                joints = global_output.joints.cpu().numpy()[:, :22, :].reshape(batch_size, -1, 3)  # (T, 22, 3)
                velocity = np.linalg.norm(np.diff(joints-results[name]['trans_world'].reshape(batch_size, 1, 3), axis=0), axis=-1)  # (T-1, 22)
                velocity_sum = np.max(velocity, axis=-1).sum()  # (T-1,)
                final_velocity = velocity_sum / results[name]['fps']
                
                issues, _ = detect_issues(trans=yup_to_zup(results[name]['trans_world']).reshape(batch_size, 3), 
                              joints3d=yup_to_zup(joints).reshape(batch_size, -1, 3), 
                              global_orient=axis_angle_yup_to_zup(results[name]['pose_world'][:,:3], 90).reshape(batch_size, 3),
                              ignore_sitting=args.ignore_sitting
                )
                if not filter_flag and args.velocity_threshold > 0 and final_velocity < args.velocity_threshold:
                    filter_flag = True

                text = results[name]['text'] if 'text' in results[name] else "No label found."

                if not args.ignore_sitting:
                    object_support_action = [' sits ',' sitting ', 'ride', ' ski', 'upstairs', 'downstairs', ' lying ', ' lies ', ' skating ']
                    for action in object_support_action:
                        if action in text.lower():
                            issues.append(f"Need object supporting (sit, lie, ride, ski, upstairs, downstairs)")
                            break
                
                if args.filter_abnormal and len(issues) > 0:
                    filter_flag = True
                    print(f"Filtered {video_name}_{name} due to detected issues: {issues}")
                
                # Store filtered files for logging when only_filtered is True
                if filter_flag and args.only_filtered:
                    filtered_files.append(f"{output_folder.replace('video_datasets/output_','')}_{video_name}_{name}")

                if (filter_flag and not args.only_filtered) or \
                    (not filter_flag and args.only_filtered):
                    continue
                
                if args.visualize:
                    os.makedirs(output_path_video, exist_ok=True)

                    run_vis_video_overlay_gt_pred(
                        device, video_file, results, output_path_video, smplx_model=smplx_model,
                        sid=name, mode=[0, 1, 2, 3], prediction=new_data
                    )

                if args.action_object_statistics:
                    action_object_key = os.path.join(output_path, f"{video_name}_{name}.mp4")
                    if action_object_key not in action_object_class:
                        print(f"Action object key not found in action_object_class: {action_object_key}")
                        continue
                    object_class = action_object_class[action_object_key]['object']
                    action_class = action_object_class[action_object_key]['action']
                    output_failed_analysis["action"][action_class] += 1
                    output_failed_analysis["object"][object_class] += 1
                
                    # Calculate success rate (only when use_prediction is True)
                    if args.use_prediction and motion_idx is not None:
                        is_success = motion_idx not in failed_motion_ids
                        
                        # Update action success rate
                        output_failed_analysis["action_success_rate"][action_class]["total"] += 1
                        if is_success:
                            output_failed_analysis["action_success_rate"][action_class]["success"] += 1
                        
                        # Update object success rate
                        output_failed_analysis["object_success_rate"][object_class]["total"] += 1
                        if is_success:
                            output_failed_analysis["object_success_rate"][object_class]["success"] += 1
                
                total_remaining_videos += 1
                if args.visualize:     
                    detected_issue = '; '.join(issues) if len(issues) > 0 else 'None'
                    
                    # Build the text with error information when using prediction
                    if args.action_object_statistics:
                        text_parts = [
                            f"Action: {action_class}",
                            f"Object: {object_class}",
                            f"Text: {text}",
                            f"Bbox Size: {bbox_size:.2f}",
                            f"Detected issue: {detected_issue}",
                        ]
                    else:
                        text_parts = [
                            f"Text: {text}",
                            f"Bbox Size: {bbox_size:.2f}",
                            f"Detected issue: {detected_issue}",
                        ]
                    
                    # Add final velocity if calculated
                    if final_velocity is not None:
                        text_parts.append(f"Local pose Velocity: {final_velocity:.6f}")
                    
                    # Add motion information when using prediction
                    if args.use_prediction and motion_idx is not None:
                        is_success = motion_idx not in failed_motion_ids
                        success_status = "Success" if is_success else "Failed"
                        text_parts.append(f"Status: {success_status}")
                        
                        if current_motion_error is not None:
                            text_parts.append(f"Max MPJPE: {current_motion_error:.6f}")
                        else:
                            text_parts.append("Max MPJPE: N/A")
                    
                    final_text = "\n".join(text_parts)
                    
                    # write the text to a file
                    if not os.path.exists(os.path.join(output_path_video, 'label.txt')):
                        with open(os.path.join(output_path_video, 'label.txt'), 'w') as f:
                            f.write(final_text)
    
    # sort the action and object counts
    if args.action_object_statistics:
        output_failed_analysis["action"] = dict(sorted(output_failed_analysis["action"].items(), key=lambda item: item[1], reverse=True))
        output_failed_analysis["object"] = dict(sorted(output_failed_analysis["object"].items(), key=lambda item: item[1], reverse=True))

        # Calculate and sort success rates (only when use_prediction is True)
        if args.use_prediction:
            # Convert success rate data to final format with calculated percentages
            action_success_rates = {}
            for action, stats in output_failed_analysis["action_success_rate"].items():
                success_rate = (stats["success"] / stats["total"]) * 100 if stats["total"] > 0 else 0
                action_success_rates[action] = {
                    "total": stats["total"],
                    "success": stats["success"],
                    "success_rate": round(success_rate, 2)
                }
            
            object_success_rates = {}
            for obj, stats in output_failed_analysis["object_success_rate"].items():
                success_rate = (stats["success"] / stats["total"]) * 100 if stats["total"] > 0 else 0
                object_success_rates[obj] = {
                    "total": stats["total"],
                    "success": stats["success"],
                    "success_rate": round(success_rate, 2)
                }
            
            # Sort by success rate (descending)
            output_failed_analysis["action_success_rate"] = dict(
                sorted(action_success_rates.items(), key=lambda item: item[1]["success_rate"], reverse=True)
            )
            output_failed_analysis["object_success_rate"] = dict(
                sorted(object_success_rates.items(), key=lambda item: item[1]["success_rate"], reverse=True)
            )

        # Save the analysis results to a JSON file
        with open(output_failed_analysis_file, 'w') as f:
            json.dump(output_failed_analysis, f, indent=4)
        print(f"motion analysis saved to {output_failed_analysis_file}")

    # Save filtered files list when only_filtered is True
    if args.only_filtered and filtered_files:
        filtered_files_output = os.path.join(args.output_video_folder, f'filtered_files_{args.split}.txt')
        with open(filtered_files_output, 'w') as f:
            for file_name in filtered_files:
                f.write(f"{file_name}\n")
        print(f"Filtered files list saved to {filtered_files_output}")
        print(f"Total filtered files: {len(filtered_files)}")

    print(f"Total remaining videos: {total_remaining_videos}")
    
    # Print success rate summary when use_prediction is True
    if args.action_object_statistics and args.use_prediction:
        print("\n=== Success Rate Summary ===")
        print(f"Action classes with highest success rates:")
        for i, (action, stats) in enumerate(list(output_failed_analysis["action_success_rate"].items())[:5]):
            print(f"  {i+1}. {action}: {stats['success_rate']}% ({stats['success']}/{stats['total']})")
        
        print(f"\nObject classes with highest success rates:")
        for i, (obj, stats) in enumerate(list(output_failed_analysis["object_success_rate"].items())[:5]):
            print(f"  {i+1}. {obj}: {stats['success_rate']}% ({stats['success']}/{stats['total']})")
            
if __name__ == "__main__":
    args = parse_args()
    main(args)



