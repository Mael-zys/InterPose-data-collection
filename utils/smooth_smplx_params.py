import numpy as np
from scipy.signal import savgol_filter
from scipy.ndimage import gaussian_filter1d
import scipy.spatial.transform as transform
from scipy.spatial.transform import Rotation as R, Slerp
import torch

def smooth_smplx_data(data, method='savgol', method_rot='slerp', window_size=15, fps=30):
    """
    Smooth SMPLX parameter data using different strategies for translation and rotation
    
    Parameters:
        data: Dictionary containing SMPLX parameters
        method: Smoothing method ('savgol', 'gaussian', 'moving_average')
        window_size: Smoothing window size
        fps: Frame rate, used to adjust smoothing parameters
        
    Returns:
        Dictionary with smoothed data
    """
    smoothed_data = {}
    sequence_length = next(iter(data.values())).shape[0] if data else 0
    
    # If sequence is too short for smoothing
    if sequence_length < window_size:
        window_size = min(5, sequence_length - (1 if sequence_length % 2 == 0 else 0))
        if window_size < 3:  # If window is too small, don't smooth
            return data.copy()
    
    # Copy data that doesn't need smoothing
    for key in data.keys():
        if key in ['frame_numbers', 'betas', 'gender', 'shapedirs', 'v_template', 'faces']:
            smoothed_data[key] = data[key]
            continue
            
        # Get data
        values = data[key]
        
        # Check if data is an array with sufficient length
        if not isinstance(values, np.ndarray) or values.shape[0] < 3:
            smoothed_data[key] = values
            continue
            
        # Choose different smoothing methods based on parameter type
        if key in ['transl', 'trans_world', 'trans']:
            # Translation data - apply linear smoothing directly
            smoothed_data[key] = smooth_linear_data(values, method, window_size)
        elif key in ['global_orient', 'body_pose', 'left_hand_pose', 'right_hand_pose', 'jaw_pose', 'pose_world', 'pose']:
            # Rotation data - use rotation-specific smoothing
            smoothed_data[key] = smooth_rotation_data(values, method_rot, window_size)
        elif key in ['expression']:
            # Expression parameters - use slightly milder smoothing
            smoothed_data[key] = smooth_linear_data(values, method, window_size, strength=0.7)
        elif key in ['joints', 'vertices']:
            # 3D position data - use position-specific smoothing
            smoothed_data[key] = smooth_position_data(values, method, window_size)
        else:
            # Other data - default smoothing
            # smoothed_data[key] = smooth_linear_data(values, method, window_size)
            smoothed_data[key] = values
    
    return smoothed_data

def smooth_linear_data(data, method='savgol', window_size=15, strength=1.0):
    """Smooth linear data, such as translations"""
    original_shape = data.shape
    
    # Reshape data for processing
    reshaped_data = data.reshape(original_shape[0], -1)
    smoothed = np.zeros_like(reshaped_data)
    
    # Apply smoothing to each dimension
    for i in range(reshaped_data.shape[1]):
        signal = reshaped_data[:, i]
        
        if method == 'savgol':
            # Savitzky-Golay filter
            polyorder = min(3, window_size - 1) if window_size > 3 else 1
            try:
                smoothed[:, i] = savgol_filter(signal, window_size, polyorder)
            except:
                smoothed[:, i] = signal  # If failed, use original signal
                
        elif method == 'gaussian':
            # Gaussian filter
            sigma = window_size / 6.0  # One sixth of window size
            smoothed[:, i] = gaussian_filter1d(signal, sigma)
            
        elif method == 'moving_average':
            # Moving average
            kernel = np.ones(window_size) / window_size
            # Implement moving average using convolution
            padded = np.pad(signal, (window_size//2, window_size//2), mode='edge')
            smoothed[:, i] = np.convolve(padded, kernel, mode='valid')
    
    # Apply smoothing strength (allows partial smoothing)
    if strength < 1.0:
        smoothed = strength * smoothed + (1.0 - strength) * reshaped_data
    
    # Restore original shape
    return smoothed.reshape(original_shape)

def ensure_quaternion_continuity(quats):
    """Ensure quaternion sign continuity to avoid sudden flips"""
    quats = np.copy(quats)
    for i in range(1, len(quats)):
        if np.dot(quats[i], quats[i-1]) < 0:
            quats[i] = -quats[i]
    return quats

def smooth_quaternions_slerp(quats, window_size):
    """Smooth quaternion sequences using SLERP with a sliding window"""
    quats = ensure_quaternion_continuity(quats)  
    half_window = window_size // 2
    n = len(quats)
    result = np.zeros_like(quats)

    for i in range(n):
        start = max(0, i - half_window)
        end = min(n, i + half_window + 1)
        window_quats = quats[start:end]

        rots = transform.Rotation.from_quat(window_quats)
        mean_rot = rots.mean()
        result[i] = mean_rot.as_quat()

    result = ensure_quaternion_continuity(result) 
    return result

def smooth_quaternions_logmap(quats, window_size):
    """Smooth quaternion sequence using log map averaging"""
    half_window = window_size // 2
    n = len(quats)
    quats = ensure_quaternion_continuity(quats)  
    result = np.zeros_like(quats)

    for i in range(n):
        start = max(0, i - half_window)
        end = min(n, i + half_window + 1)
        window_quats = quats[start:end]

        base = transform.Rotation.from_quat(window_quats[0])
        base_inv = base.inv()
        relative_rots = base_inv * transform.Rotation.from_quat(window_quats)
        log_rots = relative_rots.as_rotvec()
        mean_log = np.mean(log_rots, axis=0)
        mean_rot = base * transform.Rotation.from_rotvec(mean_log)

        result[i] = mean_rot.as_quat()
        
    result = ensure_quaternion_continuity(result) 
    return result

def smooth_rotation_rotvec(data, window_size=15, polyorder=2):
    """Smooth rotation data in axis-angle (rotation vector) space"""
    original_shape = data.shape
    reshaped = data.reshape(original_shape[0], -1, 3)

    smoothed = np.zeros_like(reshaped)
    for j in range(reshaped.shape[1]):
        for k in range(3):
            smoothed[:, j, k] = savgol_filter(reshaped[:, j, k], window_size, polyorder, mode='interp')
    
    return smoothed.reshape(original_shape)


def detect_angle_jumps_improved(quats, threshold_deg=30, noise_window=3, cumulative_threshold=45):
    """
    Improved jump detection that handles consecutive jumps and filters noise
    
    Parameters:
    quats: (N, 4) quaternion array
    threshold_deg: threshold in degrees to detect individual jumps
    noise_window: window size to analyze for noise vs true jumps
    cumulative_threshold: cumulative angle change to detect gradual but significant changes
    
    Returns: 
    jumps: list of (index, angle, jump_type) tuples
    frame_angles: list of angles between consecutive frames
    """
    rots = R.from_quat(quats)
    jumps = []
    frame_angles = []
    
    # Calculate all frame-to-frame angles
    for i in range(1, len(quats)):
        relative_rot = rots[i - 1].inv() * rots[i]
        angle_deg = relative_rot.magnitude() * 180 / np.pi
        frame_angles.append((i, angle_deg))
    
    # No frames to analyze
    if not frame_angles:
        return [], []
    
    # Step 1: Detect potential jump candidates (frames exceeding threshold)
    candidates = [(idx, angle) for idx, angle in frame_angles if angle > threshold_deg]
    
    # Step 2: Filter out noise by checking surrounding frames
    filtered_jumps = []
    for idx, angle in candidates:
        # Check if this is part of a gradual change or isolated spike
        window_start = max(0, idx - noise_window)
        window_end = min(len(frame_angles), idx + noise_window)
        
        # Calculate average angle change in surrounding frames (excluding current)
        surrounding_angles = [a for i, a in frame_angles[window_start:window_end] if i != idx]
        if surrounding_angles:
            avg_surrounding = sum(surrounding_angles) / len(surrounding_angles)
            
            # If current angle is much larger than average, it's likely a true jump
            if angle > avg_surrounding * 2:
                filtered_jumps.append((idx, angle, 'abrupt'))
    
    # Step 3: Detect cumulative changes (multiple small changes adding up)
    i = 0
    while i < len(frame_angles):
        cumulative_angle = 0
        start_idx = frame_angles[i][0]
        
        # Accumulate angles over consecutive frames
        j = i
        while j < len(frame_angles) and j < i + noise_window:
            cumulative_angle += frame_angles[j][1]
            j += 1
            
            # If cumulative angle exceeds threshold and not already detected
            if cumulative_angle > cumulative_threshold:
                end_idx = frame_angles[j-1][0]
                
                # Check if this overlaps with any abrupt jumps
                overlap = False
                for jump_idx, _, jump_type in filtered_jumps:
                    if start_idx <= jump_idx <= end_idx and jump_type == 'abrupt':
                        overlap = True
                        break
                
                if not overlap:
                    # Record the middle frame of the cumulative change
                    mid_idx = start_idx + (end_idx - start_idx) // 2
                    filtered_jumps.append((mid_idx, cumulative_angle, 'cumulative'))
                break
        
        i += 1
    
    # Sort jumps by frame index
    filtered_jumps.sort(key=lambda x: x[0])
    
    # Merge nearby jumps (within noise_window of each other)
    merged_jumps = []
    i = 0
    while i < len(filtered_jumps):
        current = filtered_jumps[i]
        
        # Look ahead for nearby jumps to merge
        j = i + 1
        while j < len(filtered_jumps) and filtered_jumps[j][0] - current[0] <= noise_window:
            # Keep the one with larger angle
            if filtered_jumps[j][1] > current[1]:
                current = filtered_jumps[j]
            j += 1
        
        merged_jumps.append(current)
        i = j
    
    return merged_jumps, frame_angles  

def fix_quaternion_jumps_with_history(quats, threshold_deg=30, history_frames=5, forward_window=10, 
                                     stable_threshold_factor=0.5, max_passes=2):
    """
    Detect and fix abrupt rotation jumps by interpolating from historical average to next stable segment
    
    Parameters:
    quats: numpy array of shape (N, 4) containing quaternions
    threshold_deg: threshold in degrees to detect jumps
    history_frames: number of frames before the jump to average
    forward_window: maximum number of frames forward to search for stable segment
    stable_threshold_factor: factor to multiply threshold_deg for stable segment detection
    max_passes: maximum number of detection/fixing passes
    
    Returns:
    fixed_quats: quaternions with jumps fixed
    jumps: list of all jumps detected and fixed
    """
    # Input validation
    if quats is None or len(quats) < 2:
        return quats, []
        
    quats = ensure_quaternion_continuity(quats)
    fixed_quats = np.copy(quats)
    
    all_fixed_jumps = []
    
    # Multiple passes to handle cases where fixing one jump reveals others
    for pass_num in range(max_passes):
        modified_frames = np.zeros(len(quats), dtype=bool)
        # Detect jumps using improved algorithm
        jumps, frame_angles = detect_angle_jumps_improved(fixed_quats, threshold_deg)
        
        # print(f"Pass {pass_num + 1}: Detected {len(jumps)} jumps")
        if not jumps:
            break
        
        # Sort jumps by frame index to ensure we process them in order
        jumps.sort(key=lambda x: x[0])
        
        # Track if any jumps were fixed in this pass
        any_fixed_this_pass = False
        
        # Process jumps in order
        for jump_idx, angle, jump_type in jumps:
            # Skip if this jump has already been fixed
            if modified_frames[jump_idx]:
                continue
                
            # Adjust history and forward window based on jump type
            adj_history_frames = history_frames
            adj_forward_window = forward_window
            
            if jump_type == 'cumulative':
                # For cumulative jumps, use longer windows
                adj_history_frames = min(history_frames * 2, jump_idx)
                adj_forward_window = min(forward_window + 5, len(quats) - jump_idx - 1)
            
            # Find valid history frames (not previously modified)
            history_start = max(0, jump_idx - adj_history_frames)
            while history_start < jump_idx and modified_frames[history_start]:
                history_start += 1
                
            history_end = jump_idx
            
            # Skip if not enough history
            if history_end - history_start < 2:
                continue
                
            # Find next stable segment
            stable_start = None
            stable_threshold = threshold_deg * stable_threshold_factor
            min_stable_run = 3  # Require at least 3 consecutive stable frames
            
            # Safe access to frame_angles with type checking
            def get_angle(idx):
                if idx >= len(frame_angles):
                    return float('inf')
                angle_data = frame_angles[idx]
                # Handle both tuple and float formats
                if isinstance(angle_data, tuple):
                    return angle_data[1]
                return angle_data
            
            for i in range(jump_idx, min(len(quats)-1, jump_idx + adj_forward_window)):
                if get_angle(i) <= stable_threshold:
                    # Found potential stable frame, check for a run
                    stable_run_length = 1
                    for j in range(i+1, min(i+min_stable_run, len(quats)-1)):
                        if get_angle(j) <= stable_threshold:
                            stable_run_length += 1
                        else:
                            break
                            
                    if stable_run_length >= min_stable_run:
                        stable_start = i + 1
                        break
            
            # Handle case where no stable segment is found
            if stable_start is None or stable_start <= jump_idx:
                # Not enough frames available
                end_frame = min(len(quats) - 1, jump_idx + 1)
                # stable_rot = R.from_quat(fixed_quats[end_frame])
                stable_rot = R.from_quat(fixed_quats[jump_idx-1])
            else:
                # Use the stable segment start
                end_frame = stable_start
                stable_rot = R.from_quat(fixed_quats[stable_start])
            
            try:
                # Convert historical frames to rotations
                history_rots = R.from_quat(fixed_quats[history_start:history_end])
                
                # Compute mean of historical rotations
                mean_history_rot = history_rots.mean()
                
                # Check if the rotations are valid for SLERP
                # If the angle between them is close to 180 degrees, adjust slightly
                rel_rot = mean_history_rot.inv() * stable_rot
                if abs(rel_rot.magnitude() - np.pi) < 0.01:
                    # Rotations are nearly opposite, add small perturbation
                    perturb = R.from_rotvec(np.array([0.01, 0, 0]))
                    stable_rot = stable_rot * perturb
                
                # Prepare SLERP interpolation
                key_times = [0, 1]
                key_rots = R.from_quat([mean_history_rot.as_quat(), stable_rot.as_quat()])
                slerp = Slerp(key_times, key_rots)
                
                # Perform SLERP interpolation from mean history to stable frame
                for i in range(jump_idx, end_frame + 1):
                    t = (i - jump_idx) / (end_frame - jump_idx + 1e-10)
                    t = max(0, min(1, t))  # Clamp to [0, 1]
                    
                    interp_rot = slerp([t])[0]
                    fixed_quats[i] = interp_rot.as_quat()
                    
                    # Mark this frame as modified
                    modified_frames[i] = True
                
                # Record this jump as fixed
                all_fixed_jumps.append((jump_idx, angle, jump_type))
                any_fixed_this_pass = True
                    
            except Exception as e:
                # Catch potential errors during interpolation
                print(f"Error interpolating jump at frame {jump_idx}: {e}")
                continue
        
        fixed_quats = ensure_quaternion_continuity(fixed_quats)

        # If no jumps were fixed in this pass, no need for more passes
        if not any_fixed_this_pass:
            break
    
    # Final continuity check
    fixed_quats = ensure_quaternion_continuity(fixed_quats)
    
    return fixed_quats, all_fixed_jumps

def smooth_rotation_data(data, method='slerp', window_size=15):
    """Smooth rotation data using quaternions"""
    original_shape = data.shape

    if original_shape[-1] % 3 == 0:
        reshaped = data.reshape(original_shape[0], -1, 3)
        num_frames, num_joints, _ = reshaped.shape
        smoothed = np.zeros_like(reshaped)

        if method == 'savgol':
            smoothed = smooth_rotation_rotvec(data, window_size)
            return smoothed.reshape(original_shape)
        for j in range(num_joints):
            quats = transform.Rotation.from_rotvec(reshaped[:, j, :]).as_quat()
            quats = ensure_quaternion_continuity(quats)

            # for wrist
            new_window_size = window_size + 5 if j >= 20 else window_size
            threshold_deg = 15 if j >= 20 else 30
            forward_window = 10 if j >= 20 else 3
            history_frames = 3 if j >= 20 else 1
            if method == 'slerp':
                quats, _ = fix_quaternion_jumps_with_history(quats, threshold_deg=threshold_deg, history_frames=history_frames, forward_window=forward_window, 
                                                             stable_threshold_factor=0.5, max_passes=10)
                smoothed_quats = smooth_quaternions_slerp(quats, new_window_size)
            elif method == 'logmap':
                quats, _ = fix_quaternion_jumps_with_history(quats, threshold_deg=threshold_deg, history_frames=history_frames, forward_window=forward_window, 
                                                             stable_threshold_factor=0.5, max_passes=10)
                smoothed_quats = smooth_quaternions_logmap(quats, new_window_size)
            else:
                raise ValueError(f"Unknown smoothing method: {method}")

            smoothed_rotvecs = transform.Rotation.from_quat(smoothed_quats).as_rotvec()
            smoothed[:, j, :] = smoothed_rotvecs

        return smoothed.reshape(original_shape)
    else:
        print(f"Warning: Unknown rotation representation shape {original_shape}")
        return data  # Fallback or implement other smoothing if needed

def smooth_position_data(data, method='savgol', window_size=15):
    """Smooth 3D position data, such as joints or vertex positions"""
    # Position data can use linear smoothing directly
    return smooth_linear_data(data, method, window_size)


def normalize_rotation_matrix(rotation_matrix):
    """
    Normalize a rotation matrix to ensure it's orthogonal with determinant 1
    
    Parameters:
    rotation_matrix: tensor of shape [..., 3, 3] representing rotation matrices
    
    Returns:
    normalized_matrix: tensor of shape [..., 3, 3] with orthogonalized rotation matrices
    """
    original_shape = rotation_matrix.shape
    batch_size = original_shape[0]
    
    # reshape [batch_size, 3, 3]
    if len(original_shape) > 3:
        rotation_matrix = rotation_matrix.reshape(-1, 3, 3)
    
    # Use Gram-Schmidt process to orthogonalize the rotation matrix
    u, s, v = torch.svd(rotation_matrix)
    normalized_matrix = torch.bmm(u, v.transpose(1, 2))
    
    # Ensure proper rotation (determinant = 1)
    det = torch.det(normalized_matrix).unsqueeze(-1).unsqueeze(-1)
    # If determinant is negative, flip the last column
    flip_mask = (det < 0).float()
    
    correction = torch.eye(3, device=rotation_matrix.device).unsqueeze(0).repeat(batch_size, 1, 1)
    correction[:, 2, 2] = -1
    
    corrected_matrix = torch.bmm(normalized_matrix, correction)
    normalized_matrix = flip_mask * corrected_matrix + (1 - flip_mask) * normalized_matrix
    
    # recover to original shape
    if len(original_shape) > 3:
        normalized_matrix = normalized_matrix.reshape(original_shape)
    
    return normalized_matrix

def global_to_local_rotation(global_rotations, parents):
    """
    Convert global rotations to local rotations
    
    Parameters:
    global_rotations: tensor of shape [batch_size, num_joints, 3, 3] representing rotation matrices of each joint in global coordinate system
    parents: list of length num_joints indicating the parent index for each joint. Root joint's parent index is typically -1
    
    Returns:
    local_rotations: tensor of shape [batch_size, num_joints, 3, 3] representing rotation matrices of each joint relative to its parent
    """
    batch_size = global_rotations.shape[0]
    num_joints = global_rotations.shape[1]
    
    # Normalize input rotation matrices
    global_rotations_normalized = torch.stack([
        normalize_rotation_matrix(global_rotations[:, i]) 
        for i in range(num_joints)
    ], dim=1)
    
    # Initialize local rotations as a copy of global rotations
    local_rotations = global_rotations_normalized.clone()
    
    # For the root joint, local rotation equals global rotation
    # For other joints, local rotation = inverse of parent's global rotation * current joint's global rotation
    for i in range(num_joints):
        parent = parents[i]
        
        # Skip the root joint
        if parent < 0:
            continue
            
        # For rotation matrices, the inverse equals the transpose
        parent_global_inv = global_rotations_normalized[:, parent].transpose(1, 2)
        
        # Local rotation = inverse of parent's global rotation * current joint's global rotation
        local_rotations[:, i] = torch.bmm(
            parent_global_inv,
            global_rotations_normalized[:, i]
        )
        
        # Normalize the result to ensure it's a valid rotation matrix
        local_rotations[:, i] = normalize_rotation_matrix(local_rotations[:, i])
    
    return local_rotations

def local_to_global_rotation(local_rotations, parents):
    """
    Convert local rotations to global rotations
    
    Parameters:
    local_rotations: tensor of shape [batch_size, num_joints, 3, 3] representing rotation matrices of each joint relative to its parent
    parents: list of length num_joints indicating the parent index for each joint. Root joint's parent index is typically -1
    
    Returns:
    global_rotations: tensor of shape [batch_size, num_joints, 3, 3] representing rotation matrices of each joint in global coordinate system
    """
    batch_size = local_rotations.shape[0]
    num_joints = local_rotations.shape[1]
    
    # Normalize input rotation matrices
    local_rotations_normalized = torch.stack([
        normalize_rotation_matrix(local_rotations[:, i]) 
        for i in range(num_joints)
    ], dim=1)
    
    # Initialize global rotations as a copy of local rotations
    global_rotations = local_rotations_normalized.clone()
    
    # Starting from the root joint, process each joint in topological order
    for i in range(num_joints):
        parent = parents[i]
        
        # Skip the root joint
        if parent < 0:
            continue
            
        # Global rotation = parent's global rotation * current joint's local rotation
        # Use bmm for batch matrix multiplication
        global_rotations[:, i] = torch.bmm(
            global_rotations[:, parent],
            local_rotations_normalized[:, i]
        )
        
        # Normalize the result to ensure it's a valid rotation matrix
        global_rotations[:, i] = normalize_rotation_matrix(global_rotations[:, i])
    
    return global_rotations
