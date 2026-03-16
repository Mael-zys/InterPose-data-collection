import json
import cv2
import os
from utils.infer_qwenvl import qwenvl_class
from tqdm import tqdm
import random
from datetime import datetime, timedelta
import re
import joblib

# random sample some videos from different stages
def random_sample_videos(json_path_list=['video_datasets/output_hdvila/url.log', 
                                                 'video_datasets/output_kinetics/url.log'],
                                                 date=None, status='quick_check_filtered', sample_number=20):
    assert status in ['quick_check_filtered', 'downloaded', 'prefiltered', 'pass_prefilter']
    total_video_list = []
    for json_path in json_path_list:
        dataset_name = json_path.split('/')[-2].replace('output_', '')
        folder_path = os.path.dirname(json_path)
        with open(json_path, 'r') as f:
            test = json.load(f)["default"]
            for k, v in test.items():
                if "processed_at" not in v:
                    continue
                if date is not None and date not in v["processed_at"]:
                    continue
                
                if v["status"] == status:
                    video_id = k.split('?v=')[-1]
                    full_body = 'True' if 'yes' in v['full-body'].lower() else 'False'
                    interaction = 'True' if 'yes' in v['interaction'].lower() else 'False'
                    title = f"{dataset_name}: {video_id}"
                    caption = f"Full-body: {full_body}; Interaction: {interaction}"
                    total_video_list.append({'url': k, 'title': title, 'caption': caption})
                else:  # prefilter
                    if v["status"] == "success":
                        # make sure the file exists for visualization
                        if not os.path.exists(k):
                            k = k.replace('.mp4', '_crop.mp4')
                            if not os.path.exists(k):
                                continue
                        filename_no_ext = os.path.splitext(os.path.basename(k))[0]
                        if status == 'pass_prefilter' and v["is_static"] == "True" and v["has_full_body"] == "True" and v["interaction_detected"] == "True":
                            # make sure the final output file exists for final visualization
                            final_file = os.path.join(folder_path, filename_no_ext, 'final_pose.pkl')
                            if not os.path.exists(final_file):
                                continue
                            title = f"{dataset_name}: {filename_no_ext}"
                            caption = f"Static: {v['is_static']}; Full-body: {v['has_full_body']}; Interaction: {v['interaction_detected']}"
                            total_video_list.append({'url': k, 'title': title, 'caption': caption})
                        elif status == 'prefiltered' and not (v["is_static"] == "True" and v["has_full_body"] == "True" and v["interaction_detected"] == "True"):
                            title = f"{dataset_name}: {filename_no_ext}"
                            caption = f"Static: {v['is_static']}; Full-body: {v['has_full_body']}; Interaction: {v['interaction_detected']}"
                            total_video_list.append({'url': k, 'title': title, 'caption': caption})
    
    # Sample from collected list
    sample_number = min(sample_number, len(total_video_list))
    sampled_videos = random.sample(total_video_list, sample_number) if sample_number > 0 else []

    print(f"\n[Random Sample] Status: {status} | Date: {date} | Total Candidates: {len(total_video_list)}")
    print(f"Sampled {sample_number} video(s)")
    return sampled_videos
        
def count_log_statistics(json_path_list=['video_datasets/output_hdvila/url.log', 
                                          'video_datasets/output_kinetics/url.log'],
                          stat_type='quick_check',
                          date=None):
    """
    Count video statistics based on specified type.
    
    Args:
        json_path_list (list): List of paths to JSON log files
        stat_type (str): Type of statistics to count ('quick_check' or 'prefilter')
        date (str): Optional filter for processed_at date
    """
    if stat_type == 'quick_check':
        print("\n[Quick Check Statistics]")
    else:  # prefilter
        print("\n[Prefilter Statistics]")
        
    for json_path in json_path_list:
        valid = 0
        total = 0
        
        with open(json_path, 'r') as f:
            test = json.load(f)["default"]
            for k, v in test.items():
                if "processed_at" not in v:
                    continue
                if date is not None and date not in v["processed_at"]:
                    continue
                
                if stat_type == 'quick_check':
                    if v["status"] == "quick_check_filtered":
                        total += 1
                    if v["status"] == "downloaded":
                        total += 1
                        valid += 1
                else:  # prefilter
                    if v["status"] == "success" or v["status"] == "filter_only":
                        total += 1
                        if v["is_static"] == "True" and v["has_full_body"] == "True" and v["interaction_detected"] == "True":
                            valid += 1
        
        ratio = valid / (total + 1e-6) * 100
        
        if stat_type == 'quick_check':
            print(f"{json_path.ljust(45)}  Downloaded: {valid:5d}  Filtered: {total - valid:5d}  Total: {total:5d}  Download Ratio: {ratio:.2f}%")
        else:  # prefilter
            print(f"{json_path.ljust(45)}  Valid: {valid:5d}  Invalid: {total - valid:5d}  Total: {total:5d}  Valid Ratio: {ratio:.2f}%")


# remove some error logs such as manually stopped, CUDA OOM and downloading error, so that we can rerun them next time.
def remove_some_logs(json_path_list=['video_datasets/output_hdvila/url.log', 'video_datasets/output_kinetics/url.log',
                    'video_datasets/output_online_video/url.log', 'video_datasets/output_Charades/url.log',
                    'video_datasets/output_UCF101/url.log']):
    for json_path in json_path_list:
        res = {"default": {}}
        with open(json_path, 'r') as f:
            test = json.load(f)["default"]
            for k,v in test.items():
                if "reserved" == v["status"] or 'CUDA out of memory' in v["status"] \
                        or 're not a bot' in v["status"] or "Error: 'video_fps'" in v["status"] \
                        or "filling out the appropriate issue template. Confirm you are on the latest version using  yt-dlp -U" in v["status"] \
                        or ("filter_only" == v["status"] and v["is_static"] == 'True' and v["has_full_body"] == 'True' and v["interaction_detected"] == 'True') \
                        or "unable to open the video" in v["status"] or 'referenced before assignment' in v["status"] or 'is not defined' in v["status"] \
                        or "index -1 is out of bounds for axis 0 with size 0" in v["status"]:
                    continue
                res["default"][k] = v
        with open(json_path, 'w') as f:
            json.dump(res, f, indent=4)

def get_video_duration_opencv(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0, 0
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    duration = frame_count / fps if fps > 0 else 0
    cap.release()
    return frame_count, duration

def count_video_statistics(video_output_list=['video_datasets/output_hdvila', 
                                               'video_datasets/output_kinetics',
                                               'video_datasets/output_online_video', 
                                               'video_datasets/output_Charades',
                                               'video_datasets/output_UCF101'],
                           date=None):
    
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm'}

    if date:
        try:
            day_start = datetime.strptime(date, "%Y-%m-%d")
            day_end = day_start + timedelta(days=1)
            start_ts = day_start.timestamp()
            end_ts = day_end.timestamp()
        except ValueError:
            raise ValueError("date format should be 'YYYY-MM-DD'")
    else:
        start_ts = end_ts = None

    # Variables for grand totals
    grand_total_sequence = 0
    grand_total_frame = 0
    grand_total_duration = 0.0

    print("\n[Video Statistics]")
    for input_video_folder in video_output_list:
        total_sequence = 0
        total_frame = 0
        total_duration = 0.0

        # Compile regex to match files like: 0DJ6R_0_0.mp4 (i.e., exactly two underscores before .mp4)
        valid_video_pattern = re.compile(r".*_[0-9]+_[0-9]+\.mp4$", re.IGNORECASE)

        # First count the number of video files for the progress bar
        video_files = []
        for root, _, files in os.walk(input_video_folder):
            for file in files:
                if file != 'final_pose.pkl':
                    continue
                path = os.path.join(root, file)
                
                data = joblib.load(path)
                
                folder_files = os.listdir(os.path.dirname(path))
                for f in folder_files:
                    if os.path.splitext(f)[1].lower() in video_extensions and 'final.mp4' not in f:
                        temp_id = '_'.join(os.path.splitext(f)[0].split('_')[-2:])
                        video_path = os.path.join(root, f)

                        if temp_id not in data:
                            continue
                        mod_time = os.path.getmtime(video_path)
                        
                        if valid_video_pattern.match(f):  # Only match files like 0DJ6R_0_0.mp4
                            if (start_ts is None or (start_ts <= mod_time < end_ts)):
                                video_files.append(video_path)
        
        print(f"\nProcessing {len(video_files)} videos in {input_video_folder}...")
        # Process videos with progress bar
        for video_path in tqdm(video_files, desc=f"Processing {os.path.basename(input_video_folder)}"):
            frame_count, duration = get_video_duration_opencv(video_path)
            if frame_count > 0 and duration >= 2:
                total_sequence += 1
                total_frame += frame_count
                total_duration += duration

        avg_frame = total_frame / total_sequence if total_sequence > 0 else 0
        avg_duration = total_duration / total_sequence if total_sequence > 0 else 0
        total_duration_hr = total_duration / 3600

        # Print statistics for each folder
        print(f"Folder: {input_video_folder}")
        print(f"  ▶ Total Videos       : {total_sequence}")
        print(f"  ▶ Total Frames       : {total_frame:,}")
        print(f"  ▶ Avg Frames/Video   : {avg_frame:.2f}")
        print(f"  ▶ Avg Duration/Video : {avg_duration:.2f} sec")
        print(f"  ▶ Total Duration     : {total_duration:.2f} sec ({total_duration_hr:.2f} hr)")
        print("-" * 60)

        # Accumulate to grand totals
        grand_total_sequence += total_sequence
        grand_total_frame += total_frame
        grand_total_duration += total_duration

    # Calculate grand averages
    grand_avg_frame = grand_total_frame / grand_total_sequence if grand_total_sequence > 0 else 0
    grand_avg_duration = grand_total_duration / grand_total_sequence if grand_total_sequence > 0 else 0
    grand_total_duration_hr = grand_total_duration / 3600

    # Print overall statistics
    print("\n[Overall Statistics]")
    print(f"  ▶ Total Videos       : {grand_total_sequence}")
    print(f"  ▶ Total Frames       : {grand_total_frame:,}")
    print(f"  ▶ Avg Frames/Video   : {grand_avg_frame:.2f}")
    print(f"  ▶ Avg Duration/Video : {grand_avg_duration:.2f} sec")
    print(f"  ▶ Total Duration     : {grand_total_duration:.2f} sec ({grand_total_duration_hr:.2f} hr)")
    print("=" * 60)

def count_action_object_statistics(video_output_list=['video_datasets/output_hdvila', 
                                               'video_datasets/output_kinetics',
                                               'video_datasets/output_online_video', 
                                               'video_datasets/output_Charades',
                                               'video_datasets/output_UCF101'], 
                                               vlm_model=None, date=None):
    
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm'}

    if date:
        try:
            day_start = datetime.strptime(date, "%Y-%m-%d")
            day_end = day_start + timedelta(days=1)
            start_ts = day_start.timestamp()
            end_ts = day_end.timestamp()
        except ValueError:
            raise ValueError("date format should be 'YYYY-MM-DD'")
    else:
        start_ts = end_ts = None

    # Variables for grand totals
    grand_total_sequence = 0
    grand_total_action = set()
    grand_total_object = set()
    
    print("\n[Action & Object Statistics]")
    for input_video_folder in video_output_list:
        # Path to store action/object classification results
        final_json_path = os.path.join(input_video_folder, 'action_object_class.json')
        
        # Load existing results if available
        if os.path.exists(final_json_path):
            with open(final_json_path, 'r') as f:
                final_json = json.load(f)
            print(f"Loaded existing classification results from {final_json_path}")
        else:
            final_json = {}
            print(f"No existing classification results found. Creating new file at {final_json_path}")
        
        # Variables for folder statistics
        total_sequence = 0
        new_videos_processed = 0
        total_action = set()
        total_object = set()
        
        # Compile regex to match files like: 0DJ6R_0_0.mp4 (i.e., exactly two underscores before .mp4)
        valid_video_pattern = re.compile(r".*_[0-9]+_[0-9]+\.mp4$", re.IGNORECASE)

        # First count the number of video files for the progress bar
        video_paths = []
        for root, _, files in os.walk(input_video_folder):
            for file in files:
                if file != 'final_pose.pkl':
                    continue
                path = os.path.join(root, file)

                data = joblib.load(path)
                
                folder_files = os.listdir(os.path.dirname(path))
                for f in folder_files:
                    if os.path.splitext(f)[1].lower() in video_extensions and 'final.mp4' not in f:
                        temp_id = '_'.join(os.path.splitext(f)[0].split('_')[-2:])
                        video_path = os.path.join(root, f)
                        if temp_id not in data:
                            continue
                        mod_time = os.path.getmtime(video_path)
                        
                        if valid_video_pattern.match(f):  # Only match files like 0DJ6R_0_0.mp4
                            if (start_ts is None or (start_ts <= mod_time < end_ts)):
                                video_paths.append(video_path)
        
        print(f"\nProcessing {len(video_paths)} videos in {input_video_folder}...")
        
        # Process all videos with a progress bar
        for video_path in tqdm(video_paths, desc=f"Processing {os.path.basename(input_video_folder)}"):
            # Use existing classification if available
            if video_path in final_json:
                if final_json[video_path]['action']:
                    total_action.add(final_json[video_path]['action'])
                if final_json[video_path]['object']:
                    total_object.add(final_json[video_path]['object'])
                total_sequence += 1
                continue
            
            # Get classification from VLM model if needed
            if vlm_model:
                file = os.path.basename(video_path)
                file_index = '_'.join(file.split('.')[-2].split('_')[1:])
                root = os.path.dirname(video_path)
                text_path = os.path.join(root, f'text_{file_index}.txt')
                
                # Read caption if available
                caption = ''
                if os.path.exists(text_path):
                    with open(text_path, 'r') as f:
                        caption = f.read().strip()
                
                # Run classification
                try:
                    res = vlm_model.run_classification(video_path, caption)
                    final_json[video_path] = res
                except:
                    continue
                
                # Add to totals
                if res['action']:
                    total_action.add(res['action'])
                if res['object']:
                    total_object.add(res['object'])
                total_sequence += 1
                
                # Increment new videos counter
                new_videos_processed += 1
                
                # Save periodically (every 50 new videos)
                if new_videos_processed % 50 == 0:
                    print(f"Processed {new_videos_processed} new videos. Saving intermediate results...")
                    with open(final_json_path, 'w') as f:
                        json.dump(final_json, f, indent=2)
        
        # Save updated json
        with open(final_json_path, 'w') as f:
            json.dump(final_json, f, indent=2)
        
        # Print statistics for each folder
        print(f"Folder: {input_video_folder}")
        print(f"  ▶ Total Videos       : {total_sequence}")
        print(f"  ▶ Unique Actions     : {len(total_action)}")
        print(f"  ▶ Unique Objects     : {len(total_object)}")
        print(f"  ▶ New Videos Processed: {new_videos_processed}")
        print("-" * 60)
        
        # Accumulate to grand totals
        grand_total_sequence += total_sequence
        grand_total_action.update(total_action)
        grand_total_object.update(total_object)
    
    # Print overall statistics
    print("\n[Overall Statistics]")
    print(f"  ▶ Total Videos       : {grand_total_sequence}")
    print(f"  ▶ Unique Actions     : {len(grand_total_action)}")
    print(f"  ▶ Unique Objects     : {len(grand_total_object)}")
    print("=" * 60)
    
    # Return the results
    return {
        "total_videos": grand_total_sequence,
        "unique_actions": list(grand_total_action),
        "unique_objects": list(grand_total_object)
    }

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--log_date', type=str, default=None,
                        help='Date used for filtering logs, e.g., 2025-04-11')
    parser.add_argument('--log_file_paths', type=str,
                        default='video_datasets/output_hdvila/url.log,video_datasets/output_kinetics/url.log,video_datasets/output_Charades/url.log,video_datasets/output_online_video/url.log',
                        help='Comma-separated log file paths')
    parser.add_argument("--remove_error_log", action="store_true", help='remove_error_log')
    parser.add_argument("--count_action_object", action="store_true", help='remove_error_log')
    parser.add_argument('--output_class_file', type=str, default='video_datasets/all_output_class.json',
                        help='output file path for action and object class')
    opt = parser.parse_args()
    
    output_log_list = opt.log_file_paths.split(',')
    if opt.remove_error_log:
        remove_some_logs(output_log_list)

    else:
        output_list = [os.path.dirname(log_path) for log_path in output_log_list]
        
        count_log_statistics(output_log_list, stat_type='quick_check', date=opt.log_date)
        count_log_statistics(output_log_list, stat_type='prefilter', date=opt.log_date)
        count_video_statistics(output_list, date=opt.log_date)

        if opt.count_action_object:
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"
            vlm_model = qwenvl_class()
            res = count_action_object_statistics(output_list, vlm_model=vlm_model, date=opt.log_date)
            with open(opt.output_class_file, 'w') as f:
                json.dump(res, f, indent=2)