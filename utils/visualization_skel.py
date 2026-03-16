import warnings
warnings.filterwarnings("ignore")
import os
import numpy as np
import torch
import smplx
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import imageio.v2 as imageio
import tempfile
from tqdm import tqdm
import argparse
import cv2

def round_to_16(x):
    return (x + 15) // 16 * 16

def set_axes_equal(ax):
    """Make 3D plot axes equal scale"""
    limits = np.array([
        ax.get_xlim3d(),
        ax.get_ylim3d(),
        ax.get_zlim3d(),
    ])
    
    origin = np.mean(limits, axis=1)
    radius = 0.5 * np.max(np.abs(limits[:, 1] - limits[:, 0]))
    
    ax.set_xlim3d([origin[0] - radius, origin[0] + radius])
    ax.set_ylim3d([origin[1] - radius, origin[1] + radius])
    ax.set_zlim3d([origin[2] - radius, origin[2] + radius])

SMPLX_BODY_CONNECTIONS = [
    # Spine
    (0, 3), (3, 6), (6, 9), (9, 12), (12, 15),
    
    # Left leg
    (0, 1), (1, 4), (4, 7), (7, 10),
    
    # Right leg
    (0, 2), (2, 5), (5, 8), (8, 11),
    
    # Left arm (stop at wrist)
    (12, 13), (13, 16), (16, 18), (18, 20),
    
    # Right arm (stop at wrist)
    (12, 14), (14, 17), (17, 19), (19, 21),
    
    # Optional: neck to head
    (15, 12)
]


# Merge all connections
SMPLX_CONNECTIONS = SMPLX_BODY_CONNECTIONS


def visualize_smplx_sequence(params, model_path, output_path, start_frame=0, 
                            end_frame=None, skip_frames=1, device='cuda', fps=30, data_yup=True):
    """Visualize SMPLX motion sequence with floor"""
    device = torch.device(device if torch.cuda.is_available() else 'cpu')

    # Get sequence length
    seq_length = params['transl'].shape[0]
    
    if end_frame is None:
        end_frame = seq_length
    
    # Limit range
    start_frame = max(0, min(start_frame, seq_length - 1))
    end_frame = max(start_frame + 1, min(end_frame, seq_length))
    
    # Create frame indices list
    frame_indices = list(range(start_frame, end_frame, skip_frames))
    batch_size = len(frame_indices)
    
    print(f"Sequence length={seq_length}, FPS={fps}, Processing {batch_size} frames")
    
    # Create SMPLX model with appropriate batch size
    gender = params.get('gender', 'neutral')
    if isinstance(gender, np.ndarray) and gender.size > 0:
        gender = str(gender[()])
    
    model = smplx.create(model_path, model_type='smplx', gender=gender, use_face_contour=True,
                         num_expression_coeffs=10, batch_size=batch_size, device=device, use_pca=False, flat_hand_mean=True)
    
    # Ensure model is on specified device
    model.to(device)

    # Get face indices
    faces = model.faces

    # Prepare batch parameters for SMPLX
    batch_params = {}
    
    # Process other parameters
    for key in params:
        if key in ['fps', 'frame_numbers', 'gender', 'betas']:
            continue
            
        if isinstance(params[key], np.ndarray) and params[key].size > 0:
            # Check if parameter exists for all required frames
            if params[key].shape[0] > max(frame_indices):
                # Extract data for all frames in batch
                batch_data = np.array([params[key][i] for i in frame_indices])
                
                # Convert to tensor
                tensor = torch.tensor(batch_data, device=device).float()
                
                # Adjust shape based on parameter type
                if key in ['global_orient', 'jaw_pose', 'leye_pose', 'reye_pose']:
                    tensor = tensor.reshape(batch_size, 3)
                elif key in ['body_pose']:
                    tensor = tensor.reshape(batch_size, 21, 3)
                elif key in ['left_hand_pose', 'right_hand_pose']:
                    tensor = tensor.reshape(batch_size, 15, 3)
                elif key in ['expression']:
                    tensor = tensor.reshape(batch_size, 10)
                elif key in ['transl']:
                    tensor = tensor.reshape(batch_size, 3)

                batch_params[key] = tensor
    
    # Forward pass to get SMPLX output for all frames at once
    try:
        output = model(**batch_params)
    except RuntimeError as e:
        print(f"Error in batch processing:")
        for k, v in batch_params.items():
            print(f"  {k}: {v.shape}")
        raise e
    
    # Get vertices for all frames
    all_vertices = output.vertices.detach().cpu().numpy()
    
    # Apply coordinate transformation to all vertices
    all_transformed_vertices = []
    for vertices in all_vertices:
        transformed = vertices.copy()
        if data_yup:
            transformed[:, 0] = vertices[:, 0]      # x_new = -x
            transformed[:, 1] = vertices[:, 2]      # y_new = z
            transformed[:, 2] = -vertices[:, 1]     # z_new = y
        all_transformed_vertices.append(transformed)
    
    # Calculate floor dimensions based on all transformed vertices
    all_transformed_array = np.vstack(all_transformed_vertices)
    min_x, max_x = np.min(all_transformed_array[:, 0]), np.max(all_transformed_array[:, 0])
    min_y, max_y = np.min(all_transformed_array[:, 1]), np.max(all_transformed_array[:, 1])
    
    # Add some padding to floor dimensions
    padding = 0.3  # in meters
    floor_min_x, floor_max_x = min_x - padding, max_x + padding
    floor_min_y, floor_max_y = min_y - padding, max_y + padding
    
    # Get lowest z-coordinate for floor placement (since z is up now)
    floor_z = np.min(all_transformed_array[:, 2]) - 0.01  # Slightly below the lowest point
    
    # Prepare temporary folder to store frames
    temp_dir = tempfile.mkdtemp()
    frame_files = []
    
    # Render each frame
    print("Rendering frames...")
    for i, frame_idx in enumerate(tqdm(frame_indices, desc="Rendering frames")):
        vertices = all_transformed_vertices[i]
        
        # Draw 3D model
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # Draw floor on x-y plane with z-up
        xx, yy = np.meshgrid([floor_min_x, floor_max_x], [floor_min_y, floor_max_y])
        zz = np.ones_like(xx) * floor_z
        ax.plot_surface(xx, yy, zz, color='lightgray', alpha=0.5, edgecolor='gray', 
                       linewidth=0.5, antialiased=True)
        
        # Draw mesh
        ax.scatter(vertices[:, 0], vertices[:, 1], vertices[:, 2], 
                  s=1, c='blue', alpha=0.5)
        
        # Set viewpoint and axis range
        set_axes_equal(ax)
        ax.view_init(elev=0, azim=-90)  # Fixed viewpoint
        
        # Add frame information
        frame_number = params.get('frame_numbers', np.arange(seq_length))[frame_idx] if 'frame_numbers' in params and frame_idx < len(params['frame_numbers']) else frame_idx
        ax.set_title(f"Frame {frame_idx} (Original #{frame_number})")
        
        # Hide axes
        plt.axis('off')
        
        # Save frame
        frame_file = os.path.join(temp_dir, f"frame_{frame_idx:04d}.png")
        plt.savefig(frame_file, bbox_inches='tight', pad_inches=0, dpi=150)
        frame_files.append(frame_file)
        plt.close(fig)
    
    # Create GIF
    print(f"Creating MP4: {output_path}")
    # Ensure output directory exists
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    
    first_frame = imageio.imread(frame_files[0])
    height, width, _ = first_frame.shape
    new_width = round_to_16(width)
    new_height = round_to_16(height)

    with imageio.get_writer(output_path, format="FFMPEG", fps=fps/skip_frames, codec="libx264") as writer:
        for frame_file in frame_files:
            image = imageio.imread(frame_file)
            image_resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
            writer.append_data(image_resized)
    
    # Clean up temporary files
    for frame_file in frame_files:
        os.remove(frame_file)
    os.rmdir(temp_dir)
    
    print(f"Save MP4: {output_path}")

def visualize_smplx_sequence_skel(params, model_path, output_path, start_frame=0, 
                            end_frame=None, skip_frames=1, device='cuda', fps=30, data_yup=True):
    """Visualize SMPLX motion sequence with floor"""
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    
    # Get sequence length
    seq_length = params['transl'].shape[0]
    
    if end_frame is None:
        end_frame = seq_length
    
    # Limit range
    start_frame = max(0, min(start_frame, seq_length - 1))
    end_frame = max(start_frame + 1, min(end_frame, seq_length))
    
    # Create frame indices list
    frame_indices = list(range(start_frame, end_frame, skip_frames))
    batch_size = len(frame_indices)
    
    print(f"Sequence length={seq_length}, FPS={fps}, Processing {batch_size} frames")
    
    # Create SMPLX model with appropriate batch size
    gender = params.get('gender', 'neutral')
    if isinstance(gender, np.ndarray) and gender.size > 0:
        gender = str(gender[()])
    
    model = smplx.create(model_path, model_type='smplx', gender=gender, use_face_contour=True,
                         num_expression_coeffs=10, batch_size=batch_size, device=device, use_pca=False, flat_hand_mean=True)
    
    # Ensure model is on specified device
    model.to(device)

    # Get face indices
    faces = model.faces

    # Prepare batch parameters for SMPLX
    batch_params = {}

    # Process other parameters
    for key in params:
        if key in ['fps', 'frame_numbers', 'gender']:
            continue
            
        if isinstance(params[key], np.ndarray) and params[key].size > 0:
            # Check if parameter exists for all required frames
            if params[key].shape[0] > max(frame_indices):
                # Extract data for all frames in batch
                batch_data = np.array([params[key][i] for i in frame_indices])
                
                # Convert to tensor
                tensor = torch.tensor(batch_data, device=device).float()
                
                # Adjust shape based on parameter type
                if key in ['global_orient', 'jaw_pose', 'leye_pose', 'reye_pose']:
                    tensor = tensor.reshape(batch_size, 3)
                elif key in ['body_pose']:
                    tensor = tensor.reshape(batch_size, 21, 3)
                elif key in ['left_hand_pose', 'right_hand_pose']:
                    tensor = tensor.reshape(batch_size, 15, 3)
                elif key in ['expression']:
                    tensor = tensor.reshape(batch_size, 10)
                elif key in ['transl']:
                    tensor = tensor.reshape(batch_size, 3)

                
                batch_params[key] = tensor
    
    # Forward pass to get SMPLX output for all frames at once
    try:
        output = model(**batch_params)
    except RuntimeError as e:
        print(f"Error in batch processing:")
        for k, v in batch_params.items():
            print(f"  {k}: {v.shape}")
        raise e
    
    # Get joints for all frames
    all_joints = output.joints.detach().cpu().numpy()

    # Apply coordinate transformation to all joints
    all_transformed_joints = []
    for joints in all_joints:
        transformed = joints.copy()
        if data_yup:
            transformed[:, 0] = joints[:, 0]      # x_new = -x
            transformed[:, 1] = joints[:, 2]      # y_new = z
            transformed[:, 2] = -joints[:, 1]     # z_new = y
        all_transformed_joints.append(transformed)
    
    # Calculate floor dimensions based on all transformed joints
    all_transformed_array = np.vstack(all_transformed_joints)
    min_x, max_x = np.min(all_transformed_array[:, 0]), np.max(all_transformed_array[:, 0])
    min_y, max_y = np.min(all_transformed_array[:, 1]), np.max(all_transformed_array[:, 1])
    
    # Add some padding to floor dimensions
    padding = 0.3  # in meters
    floor_min_x, floor_max_x = min_x - padding, max_x + padding
    floor_min_y, floor_max_y = min_y - padding, max_y + padding
    
    # Get lowest z-coordinate for floor placement (since z is up now)
    floor_z = np.min(all_transformed_array[:, 2]) - 0.01  # Slightly below the lowest point
    
    # Prepare temporary folder to store frames
    temp_dir = tempfile.mkdtemp()
    frame_files = []
    
    # Render each frame
    print("Rendering frames...")
    for i, frame_idx in enumerate(tqdm(frame_indices, desc="Rendering frames")):
        joints = all_transformed_joints[i]
        
        # Draw 3D model
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # Draw floor on x-y plane with z-up
        xx, yy = np.meshgrid([floor_min_x, floor_max_x], [floor_min_y, floor_max_y])
        zz = np.ones_like(xx) * floor_z
        ax.plot_surface(xx, yy, zz, color='lightgray', alpha=0.5, edgecolor='gray', 
                    linewidth=0.5, antialiased=True)
        
        # Draw skeleton joints
        ax.scatter(joints[:, 0], joints[:, 1], joints[:, 2], 
                s=15, c='red', alpha=1.0)
        
        # Draw skeleton connections (bones)
        for connection in SMPLX_CONNECTIONS:
            start_idx, end_idx = connection
            if start_idx < joints.shape[0] and end_idx < joints.shape[0]:
                ax.plot([joints[start_idx, 0], joints[end_idx, 0]],
                        [joints[start_idx, 1], joints[end_idx, 1]],
                        [joints[start_idx, 2], joints[end_idx, 2]],
                        color='blue', linewidth=2)
        
        # Set viewpoint and axis range
        set_axes_equal(ax)
        ax.view_init(elev=0, azim=-90)  # Fixed viewpoint
        
        # Add frame information
        frame_number = params.get('frame_numbers', np.arange(seq_length))[frame_idx] if 'frame_numbers' in params and frame_idx < len(params['frame_numbers']) else frame_idx
        ax.set_title(f"Frame {frame_idx} (Original #{frame_number})")
        
        # Hide axes
        plt.axis('off')
        
        # Save frame
        frame_file = os.path.join(temp_dir, f"frame_{frame_idx:04d}.png")
        plt.savefig(frame_file, bbox_inches='tight', pad_inches=0, dpi=150)
        frame_files.append(frame_file)
        plt.close(fig)
    
    # Create GIF
    print(f"Creating MP4: {output_path}")
    # Ensure output directory exists
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    
    first_frame = imageio.imread(frame_files[0])
    height, width, _ = first_frame.shape
    new_width = round_to_16(width)
    new_height = round_to_16(height)

    with imageio.get_writer(output_path, format="FFMPEG", fps=fps/skip_frames, codec="libx264") as writer:
        for frame_file in frame_files:
            image = imageio.imread(frame_file)
            image_resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
            writer.append_data(image_resized)
    
    # Clean up temporary files
    for frame_file in frame_files:
        os.remove(frame_file)
    os.rmdir(temp_dir)
    
    print(f"Save MP4: {output_path}")

def main():
    parser = argparse.ArgumentParser(description='SMPLX motion sequence visualization')
    parser.add_argument('--pkl_file', type=str, required=True, help='pickle file path')
    parser.add_argument('--model_path', type=str, default='_DATA/data/SMPLX_NEUTRAL.npz', help='SMPLX model path')
    parser.add_argument('--output', type=str, default='smplx_animation.mp4', help='Output animation file path')
    parser.add_argument('--start_frame', type=int, default=0, help='Start frame')
    parser.add_argument('--end_frame', type=int, default=None, help='End frame')
    parser.add_argument('--skip_frames', type=int, default=1, help='Frame interval')
    parser.add_argument('--device', type=str, default='cuda:0', help='Device (cuda or cpu)')
    parser.add_argument('--color', type=str, default='lightblue', help='Model color')
    parser.add_argument('--alpha', type=float, default=0.8, help='Model transparency')
    parser.add_argument('--elev', type=float, default=0, help='Viewing elevation angle')
    parser.add_argument('--azim', type=float, default=0, help='Viewing azimuth angle')
    
    args = parser.parse_args()
    
    import joblib
    try:
        results = joblib.load(args.pkl_file)
        for _id in results.keys():
            batch_size = results[_id]['pose'].shape[0]

            results[_id]['body_pose'] = results[_id]['pose_world'][:, 3:66].reshape(batch_size, 21, 3)
            results[_id]['global_orient'] = results[_id]['pose'][:, :3].reshape(batch_size, 3)
            results[_id]['betas'] = results[_id]['betas'].reshape(batch_size, 10)
            results[_id]['transl'] = results[_id]['trans_world'].reshape(batch_size, 3)
            results[_id]['left_hand_pose'] = results[_id]['left_hand_pose'].reshape(batch_size, 15, 3)
            results[_id]['right_hand_pose'] = results[_id]['right_hand_pose'].reshape(batch_size, 15, 3)

            results[_id]['expression'] = np.zeros((batch_size, 10))
            results[_id]['jaw_pose'] = np.zeros((batch_size, 3))
            results[_id]['leye_pose'] = np.zeros((batch_size, 3))
            results[_id]['reye_pose'] = np.zeros((batch_size, 3))
            
            visualize_smplx_sequence_skel(results[_id], args.model_path,
                                            args.output, fps=30)
            break
    except:
        results = np.load(args.pkl_file)
        batch_size = results['poses'].shape[0]
        params = {}
        params['body_pose'] = results['poses'][:, 3:66].reshape(batch_size, 21, 3)
        params['global_orient'] = results['poses'][:, :3].reshape(batch_size, 3)
        params['betas'] = np.tile(results['betas'][None, :], (batch_size, 1)).reshape(batch_size, 10)
        params['transl'] = results['trans'].reshape(batch_size, 3)
        params['left_hand_pose'] = results['poses'][:, 75:120].reshape(batch_size, 15, 3)
        params['right_hand_pose'] = results['poses'][:, 120:165].reshape(batch_size, 15, 3)

        params['expression'] = np.zeros((batch_size, 10))
        params['jaw_pose'] = np.zeros((batch_size, 3))
        params['leye_pose'] = np.zeros((batch_size, 3))
        params['reye_pose'] = np.zeros((batch_size, 3))
        visualize_smplx_sequence_skel(params, args.model_path,
                                        args.output, fps=30, data_yup=False)

if __name__ == "__main__":
    main()
