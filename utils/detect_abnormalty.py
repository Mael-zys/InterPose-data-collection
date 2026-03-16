import numpy as np
from scipy import signal

# Define joint indices according to your skeleton format
LEFT_FOOT_IDX = 10    
RIGHT_FOOT_IDX = 11   

# Keypoint indices for detecting sitting/squatting
PELVIS_IDX = 0
HEAD_IDX = 15
LEFT_KNEE_IDX = 4
RIGHT_KNEE_IDX = 5
LEFT_ANKLE_IDX = 7   # Added ankle joint index
RIGHT_ANKLE_IDX = 8  # Added ankle joint index
LEFT_HIP_IDX = 1     # Added hip joint index
RIGHT_HIP_IDX = 2    # Added hip joint index

def is_squatting(joints3d, sitting_mask, knee_thresh=0.2, head_pelvis_thresh=0.6):
    """
    Determine whether a frame is squatting instead of sitting.

    Args:
        joints3d (np.ndarray): 3D joint coordinates of shape (N, J, 3).
        sitting_mask (np.ndarray): Boolean array of shape (N,), indicating frames detected as sitting by pelvis height.
        knee_thresh (float): Maximum pelvis-knee height difference to be considered squatting.
        head_pelvis_thresh (float): Minimum head-pelvis height difference to be considered upright enough (i.e., not sitting).

    Returns:
        np.ndarray: Boolean array of shape (N,), indicating squatting frames among sitting candidates.
    """
    pelvis_z = joints3d[:, PELVIS_IDX, 2]
    head_z = joints3d[:, HEAD_IDX, 2]
    left_knee_z = joints3d[:, LEFT_KNEE_IDX, 2]
    right_knee_z = joints3d[:, RIGHT_KNEE_IDX, 2]

    knee_z = np.minimum(left_knee_z, right_knee_z)

    # Knee and pelvis at similar height -> candidate for squatting
    knee_close = np.abs(pelvis_z - knee_z) < knee_thresh

    # Head remains high above pelvis -> standing posture (not seated)
    head_high = (head_z - pelvis_z) > head_pelvis_thresh

    squat_mask = knee_close & head_high
    return sitting_mask & squat_mask

def detect_pose_abnormalities(joints3d):
    """
    Detect abnormal poses, such as joint penetration or implausible angles.
    """
    if joints3d is None:
        return False, 0
    
    N = joints3d.shape[0]
    abnormal_frames = []
    
    for i in range(N):
        frame_joints = joints3d[i]
        
        # Check whether the knees are excessively bent relative to the ankles
        left_knee = frame_joints[LEFT_KNEE_IDX]
        right_knee = frame_joints[RIGHT_KNEE_IDX]
        left_ankle = frame_joints[LEFT_ANKLE_IDX] if LEFT_ANKLE_IDX < frame_joints.shape[0] else frame_joints[LEFT_FOOT_IDX]
        right_ankle = frame_joints[RIGHT_ANKLE_IDX] if RIGHT_ANKLE_IDX < frame_joints.shape[0] else frame_joints[RIGHT_FOOT_IDX]
        
        # When standing, knees should not be far below the ankles
        if (left_knee[2] - left_ankle[2] < -0.8) or (right_knee[2] - right_ankle[2] < -0.8):
            abnormal_frames.append(i)
            continue
            
        # Check whether the head remains in a plausible position relative to the pelvis
        head = frame_joints[HEAD_IDX]
        pelvis = frame_joints[PELVIS_IDX]
        if head[2] - pelvis[2] < -0.5:  # Head is more than 50 cm below the pelvis
            abnormal_frames.append(i)
    
    if len(abnormal_frames) > N * 0.1:  # More than 10% of frames are abnormal
        return True, abnormal_frames[0]
    
    return False, 0

def detect_motion_smoothness(trans, joints3d=None, smoothness_thresh=3.0):
    """
    Detect motion smoothness and identify abrupt stops or turns.
    """
    if trans.shape[0] < 3:
        return False, 0
    
    # Use the third derivative (jerk) to measure smoothness
    velocity = np.diff(trans, axis=0)
    acceleration = np.diff(velocity, axis=0) 
    jerk = np.diff(acceleration, axis=0)
    
    # Compute jerk magnitude
    jerk_magnitude = np.linalg.norm(jerk, axis=1)
    
    # Excessive jerk indicates unsmooth motion
    high_jerk_mask = jerk_magnitude > smoothness_thresh
    
    if high_jerk_mask.any():
        first_idx = np.where(high_jerk_mask)[0][0] + 2  # Add 2 because diff was applied twice
        return True, first_idx
    
    return False, 0

def detect_trembling(joints3d, trembling_freq_thresh=5.0, trembling_amp_thresh=0.05, fps=30, 
                    min_motion_thresh=0.02, static_motion_thresh=0.01):
    """
    Detect trembling or high-frequency jitter.
    
    Args:
        joints3d: 3D joint coordinates with shape (N, num_joints, 3)
        trembling_freq_thresh: Trembling frequency threshold in Hz
        trembling_amp_thresh: Trembling amplitude threshold in meters or relative units
        fps: Video frame rate
        min_motion_thresh: Minimum motion threshold below which motion is treated as static
        static_motion_thresh: Noise threshold used for static scenes
    
    Returns:
        is_trembling: Whether trembling was detected
        start_frame: The detected starting frame for trembling
    """
    if joints3d is None or joints3d.shape[0] < 30:  # Require at least one second of data
        return False, 0
    
    # Use several key joints to detect trembling
    key_joints = [HEAD_IDX, PELVIS_IDX, LEFT_FOOT_IDX, RIGHT_FOOT_IDX]
    
    trembling_scores = []
    motion_levels = []
    
    for joint_idx in key_joints:
        if joint_idx >= joints3d.shape[1]:
            continue
            
        joint_pos = joints3d[:, joint_idx, :]  # (N, 3)
        
        # Estimate overall motion magnitude
        overall_motion = _calculate_motion_magnitude(joint_pos)
        motion_levels.append(overall_motion)
        
        for axis in range(3):
            pos_axis = joint_pos[:, axis]
            
            # First check whether the axis is nearly static
            axis_motion = np.std(pos_axis)
            is_static = axis_motion < static_motion_thresh
            
            if is_static:
                # Use stricter criteria for static scenes
                trembling_detected = _detect_static_trembling(pos_axis, trembling_freq_thresh, fps)
            else:
                # Use the original detection logic for dynamic scenes
                trembling_detected_freq = _detect_by_frequency(pos_axis, trembling_freq_thresh, fps)
                trembling_detected_time = _detect_by_acceleration(pos_axis, trembling_amp_thresh)
                trembling_detected = trembling_detected_freq and trembling_detected_time  # Both conditions must hold
            
            trembling_scores.append(1 if trembling_detected else 0)
    
    # Check the overall motion level
    avg_motion = np.mean(motion_levels) if motion_levels else 0
    
    # Raise the threshold when the sequence barely moves
    if avg_motion < min_motion_thresh:
        trembling_threshold = 0.4  # Static scenes need stronger evidence
    else:
        trembling_threshold = 0.2  # Keep the original threshold for dynamic scenes
    
    trembling_ratio = np.mean(trembling_scores)
    is_trembling = trembling_ratio > trembling_threshold
    
    # Simplified start-frame estimate
    start_frame = 2 if is_trembling else 0
    
    return is_trembling, start_frame

def _detect_by_frequency(pos_sequence, freq_thresh, fps):
    """Detect trembling with frequency-domain analysis."""
    if len(pos_sequence) < 30:
        return False
    
    # Remove the trend to suppress overall motion
    detrended = signal.detrend(pos_sequence)
    
    # FFT analysis
    freqs = np.fft.fftfreq(len(detrended), 1/fps)
    fft_vals = np.abs(np.fft.fft(detrended))
    
    # Keep only positive frequencies
    pos_freqs = freqs[:len(freqs)//2]
    pos_fft = fft_vals[:len(fft_vals)//2]
    
    # Check high-frequency components
    high_freq_mask = pos_freqs >= freq_thresh
    if not np.any(high_freq_mask):
        return False
    
    # Compute the high-frequency energy ratio
    total_energy = np.sum(pos_fft**2)
    high_freq_energy = np.sum(pos_fft[high_freq_mask]**2)
    
    return (high_freq_energy / total_energy) > 0.1  # High-frequency energy exceeds 10%

def _detect_by_acceleration(pos_sequence, amp_thresh):
    """Detect trembling from acceleration changes."""
    if len(pos_sequence) < 10:
        return False
    
    # Compute velocity and acceleration
    vel = np.diff(pos_sequence)
    acc = np.diff(vel)
    
    # Compute the acceleration change rate
    acc_changes = np.abs(np.diff(acc))
    
    # Count significant acceleration changes
    significant_changes = acc_changes > amp_thresh
    change_ratio = np.mean(significant_changes)
    
    return change_ratio > 0.4  # 40% of points show significant acceleration changes

def _calculate_motion_magnitude(joint_pos):
    """Compute the overall motion magnitude of a joint."""
    # Compute the standard deviation of position changes
    motion_std = np.std(joint_pos, axis=0)  # Standard deviation for each axis
    return np.mean(motion_std)  # Use the mean standard deviation as motion magnitude

def _detect_static_trembling(pos_sequence, freq_thresh, fps):
    """Detect trembling in static scenes with stricter criteria."""
    if len(pos_sequence) < 30:
        return False
    
    # Apply stricter denoising
    from scipy.signal import savgol_filter
    try:
        # Use a Savitzky-Golay filter to remove low-frequency noise
        smoothed = savgol_filter(pos_sequence, window_length=min(11, len(pos_sequence)//3), polyorder=2)
        residual = pos_sequence - smoothed
    except:
        # Fall back to a simple moving average if filtering fails
        window_size = min(5, len(pos_sequence)//4)
        smoothed = np.convolve(pos_sequence, np.ones(window_size)/window_size, mode='same')
        residual = pos_sequence - smoothed
    
    # Ensure the residual amplitude is large enough
    residual_std = np.std(residual)
    if residual_std < 0.005:  # Very small residuals are likely just noise
        return False
    
    # Frequency-domain analysis on the residual
    freqs = np.fft.fftfreq(len(residual), 1/fps)
    fft_vals = np.abs(np.fft.fft(residual))
    
    pos_freqs = freqs[:len(freqs)//2]
    pos_fft = fft_vals[:len(fft_vals)//2]
    
    # Check energy within a specific frequency band
    trembling_band = (pos_freqs >= freq_thresh) & (pos_freqs <= 15)  # 5-15 Hz is a typical trembling band
    if not np.any(trembling_band):
        return False
    
    total_energy = np.sum(pos_fft**2)
    trembling_energy = np.sum(pos_fft[trembling_band]**2)
    
    # Static scenes require a higher energy ratio
    return (trembling_energy / total_energy) > 0.25


def detect_penetration(joints3d, penetration_thresh=-0.2):
    """
    Detect whether body parts penetrate the ground.
    """
    if joints3d is None:
        return False, 0
    
    N = joints3d.shape[0]
    
    # Check whether key joints go below the ground plane
    key_joints = [LEFT_FOOT_IDX, RIGHT_FOOT_IDX, LEFT_KNEE_IDX, RIGHT_KNEE_IDX, PELVIS_IDX]
    
    for joint_idx in key_joints:
        if joint_idx >= joints3d.shape[1]:
            continue
            
        joint_z = joints3d[:, joint_idx, 2]
        penetration_mask = joint_z < penetration_thresh
        
        if penetration_mask.sum() > N * 0.1:  # More than 10% of frames penetrate the ground
            first_idx = np.where(penetration_mask)[0][0]
            return True, first_idx
    
    return False, 0

def detect_speed_abnormalities(trans, joints3d=None, min_speed_thresh=0, max_speed_thresh=0.3, 
                              abnormal_ratio_thresh=0.2):
    """
    Detect abnormal motion speed, whether too fast or too slow.
    
    Args:
        trans: Translation data with shape (N, 3)
        joints3d: Optional 3D joint data with shape (N, J, 3)
        min_speed_thresh: Minimum speed threshold in meters per frame
        max_speed_thresh: Maximum speed threshold in meters per frame
        abnormal_ratio_thresh: Threshold for the ratio of abnormal frames
    """
    if trans.shape[0] < 2:
        return False, 0
    
    # Compute overall motion speed
    velocity = np.linalg.norm(np.diff(trans, axis=0), axis=1)  # (N-1,)
    
    # Detect abnormally slow motion
    too_slow_mask = velocity < min_speed_thresh
    
    # Detect abnormally fast motion
    too_fast_mask = velocity > max_speed_thresh
    
    slow_ratio = too_slow_mask.sum() / len(velocity)
    fast_ratio = too_fast_mask.sum() / len(velocity)
    
    # Flag cases where the abnormal-frame ratio exceeds the threshold
    if fast_ratio > abnormal_ratio_thresh:
        first_idx = np.where(too_fast_mask)[0][0]
        return "speed_too_fast", first_idx
    
    # Exclude truly static sequences when checking slow motion
    if slow_ratio > 0.8:  # More than 80% of frames are very slow
        # Check whether the full sequence still covers a non-trivial range
        pos_range = np.max(trans, axis=0) - np.min(trans, axis=0)
        if np.max(pos_range) > 0.1:  # If total movement exceeds 10 cm but speed stays low, flag it
            first_idx = np.where(too_slow_mask)[0][0]
            return "speed_too_slow", first_idx
    
    return False, 0

def detect_center_of_mass_shift(joints3d, com_shift_thresh=0.3, abnormal_ratio_thresh=0.3):
    """
    Detect abnormal center-of-mass shifts.
    
    Args:
        joints3d: 3D joint data with shape (N, J, 3)
        com_shift_thresh: Center-of-mass offset threshold in meters
        abnormal_ratio_thresh: Threshold for the ratio of abnormal frames
    """
    if joints3d is None or joints3d.shape[0] < 2:
        return False, 0
    
    N = joints3d.shape[0]
    
    # Define body-part weights for center-of-mass estimation
    # Use available joints and approximate body mass distribution
    joint_weights = {}
    available_joints = []
    
    if PELVIS_IDX < joints3d.shape[1]:
        joint_weights[PELVIS_IDX] = 0.3  # Trunk core, largest weight
        available_joints.append(PELVIS_IDX)
    
    if HEAD_IDX < joints3d.shape[1]:
        joint_weights[HEAD_IDX] = 0.15  # Head
        available_joints.append(HEAD_IDX)
    
    if LEFT_KNEE_IDX < joints3d.shape[1]:
        joint_weights[LEFT_KNEE_IDX] = 0.1  # Left knee
        available_joints.append(LEFT_KNEE_IDX)
    
    if RIGHT_KNEE_IDX < joints3d.shape[1]:
        joint_weights[RIGHT_KNEE_IDX] = 0.1  # Right knee
        available_joints.append(RIGHT_KNEE_IDX)
    
    if LEFT_FOOT_IDX < joints3d.shape[1]:
        joint_weights[LEFT_FOOT_IDX] = 0.075  # Left foot
        available_joints.append(LEFT_FOOT_IDX)
    
    if RIGHT_FOOT_IDX < joints3d.shape[1]:
        joint_weights[RIGHT_FOOT_IDX] = 0.075  # Right foot
        available_joints.append(RIGHT_FOOT_IDX)
    
    if len(available_joints) < 3:  # Require at least three joints
        return False, 0
    
    # Compute the weighted center of mass
    center_of_mass = np.zeros((N, 3))
    total_weight = sum(joint_weights.values())
    
    for frame in range(N):
        weighted_pos = np.zeros(3)
        for joint_idx in available_joints:
            weight = joint_weights[joint_idx]
            weighted_pos += joints3d[frame, joint_idx] * weight
        center_of_mass[frame] = weighted_pos / total_weight
    
    # Detect abnormal center-of-mass shifts
    # 1. Offset in the XY plane relative to foot support
    if LEFT_FOOT_IDX < joints3d.shape[1] and RIGHT_FOOT_IDX < joints3d.shape[1]:
        # Compute the support center as the midpoint between the feet
        support_center = (joints3d[:, LEFT_FOOT_IDX, :2] + joints3d[:, RIGHT_FOOT_IDX, :2]) / 2
        
        # Center-of-mass position in the XY plane
        com_xy = center_of_mass[:, :2]
        
        # Distance from the center of mass to the support center
        com_offset = np.linalg.norm(com_xy - support_center, axis=1)
        
        # Detect abnormal offsets
        abnormal_shift_mask = com_offset > com_shift_thresh
        abnormal_ratio = abnormal_shift_mask.sum() / N
        
        if abnormal_ratio > abnormal_ratio_thresh:
            first_idx = np.where(abnormal_shift_mask)[0][0]
            return "center_of_mass_shift", first_idx
    
    # 2. Abnormal changes in center-of-mass height
    com_z = center_of_mass[:, 2]
    if len(com_z) > 1:
        com_z_diff = np.abs(np.diff(com_z))
        # Large height jumps in the center of mass
        large_z_change = com_z_diff > 0.3  # Height change larger than 30 cm
        if large_z_change.sum() > N * 0.1:  # More than 10% of frames show large height changes
            first_idx = np.where(large_z_change)[0][0]
            return "center_of_mass_height_jump", first_idx
    
    return False, 0


def detect_frozen_frames(trans, joints3d=None, position_thresh=0.01, joint_thresh=0.02, 
                        min_frozen_frames=60):
    """
    Detect frozen frames where the pose remains identical for many consecutive frames.
    
    Args:
        trans: Translation data with shape (N, 3)
        joints3d: Optional 3D joint data with shape (N, J, 3)
        position_thresh: Position-change threshold, typically 0.001-0.01
        joint_thresh: Joint-change threshold, typically 0.005-0.02
        min_frozen_frames: Minimum number of frozen frames
    """
    if trans.shape[0] < min_frozen_frames:
        return False, 0
    
    N = trans.shape[0]
    
    # Detect frozen translation
    trans_diff = np.linalg.norm(np.diff(trans, axis=0), axis=1)  # (N-1,)
    trans_frozen = trans_diff < position_thresh
    
    # If joint data is available, also detect frozen joints
    joint_frozen = None
    if joints3d is not None:
        # Compute the total joint change
        joints_diff = np.diff(joints3d, axis=0)  # (N-1, J, 3)
        joints_change = np.linalg.norm(joints_diff.reshape(N-1, -1), axis=1)  # (N-1,)
        joint_frozen = joints_change < joint_thresh
    
    # Combine translation and joint freezing
    if joint_frozen is not None:
        frozen_mask = trans_frozen & joint_frozen
    else:
        frozen_mask = trans_frozen
    
    # Find consecutive frozen sequences
    frozen_sequences = find_frozen_sequences(frozen_mask, min_frozen_frames)
    
    if frozen_sequences:
        # Return the start of the first frozen sequence
        return "frozen_frames", frozen_sequences[0][0]
    
    return False, 0

def find_frozen_sequences(frozen_mask, min_frozen_frames):
    """Find consecutive frozen-frame sequences."""
    frozen_sequences = []
    current_seq_start = None
    current_seq_length = 0
    
    for i, is_frozen in enumerate(frozen_mask):
        if is_frozen:
            if current_seq_start is None:
                current_seq_start = i
                current_seq_length = 1
            else:
                current_seq_length += 1
        else:
            if current_seq_start is not None and current_seq_length >= min_frozen_frames:
                frozen_sequences.append((current_seq_start, current_seq_length))
            current_seq_start = None
            current_seq_length = 0
    
    # Check the last sequence
    if current_seq_start is not None and current_seq_length >= min_frozen_frames:
        frozen_sequences.append((current_seq_start, current_seq_length))
    
    return frozen_sequences


def detect_initial_tilt(global_orient, joints3d=None, tilt_thresh=15.0):
    """
    Detect whether the initial orientation is excessively tilted.
    
    Args:
        global_orient: Global orientation data with shape (N, 3) or (N, 3, 3)
        joints3d: 3D joint coordinates with shape (N, J, 3), used for auxiliary checks
        tilt_thresh: Tilt angle threshold in degrees
    
    Returns:
        bool: Whether initial tilt was detected
    """
    import numpy as np
    from scipy.spatial.transform import Rotation as R
    
    if global_orient is None or len(global_orient) == 0:
        return False
    
    # Prefer joint-based tilt estimation when joint data is available
    return detect_tilt_from_joints(joints3d, tilt_thresh)


def detect_tilt_from_joints(joints3d, tilt_thresh=15.0):
    """
    Estimate body tilt from joints, which is usually more accurate.
    """
    import numpy as np
    
    # Use the first few frames
    initial_frames = min(5, len(joints3d))
    initial_joints = joints3d[:initial_frames]
    
    # Assume these joint indices; adjust them for your dataset if needed
    # Common spine/torso-related joint indices
    PELVIS = 0      # Pelvis
    SPINE1 = 3      # Spine 1
    NECK = 12       # Neck
    HEAD = 15       # Head
    
    # Return False if there are not enough joints
    if joints3d.shape[1] <= max(PELVIS, SPINE1, NECK, HEAD):
        return False
    
    tilt_angles = []
    
    for frame in initial_joints:
        # Compute the torso vector from the pelvis to the upper body
        pelvis = frame[PELVIS]
        
        # Try different upper-body joints if needed
        if NECK < joints3d.shape[1]:
            upper_point = frame[NECK]
        elif HEAD < joints3d.shape[1]:
            upper_point = frame[HEAD]
        elif SPINE1 < joints3d.shape[1]:
            upper_point = frame[SPINE1]
        else:
            continue
        
        # Compute the torso vector
        torso_vector = upper_point - pelvis
        
        # Skip degenerate vectors
        if np.linalg.norm(torso_vector) < 0.1:
            continue
        
        # Compute the angle to the vertical direction (positive z-axis)
        vertical = np.array([0, 0, 1])
        cos_angle = np.dot(torso_vector, vertical) / np.linalg.norm(torso_vector)
        cos_angle = np.clip(cos_angle, -1, 1)
        angle_deg = np.degrees(np.arccos(cos_angle))
        
        # The torso should point upward, so the angle should be near 0 degrees
        # If it exceeds 90 degrees, the torso points downward and is abnormal
        if angle_deg > 90:
            angle_deg = 180 - angle_deg  # Use the supplementary angle
        
        tilt_angles.append(angle_deg)
    
    if not tilt_angles:
        return False
    
    avg_tilt = np.mean(tilt_angles)
    return avg_tilt > tilt_thresh


def is_kneeling(joints3d, candidate_mask):
    """
    Detect kneeling so it can be excluded from sitting detection.
    
    Args:
        joints3d: 3D joint coordinates with shape (N, J, 3)
        candidate_mask: Mask of candidate frames
        
    Returns:
        kneel_mask: Mask of kneeling frames
    """
    import numpy as np
    
    if joints3d is None:
        return np.zeros_like(candidate_mask, dtype=bool)
    
    # Assume these joint indices; adjust them for your skeleton definition if needed
    # Common joint indices:
    HIP_LEFT = 1    # Left hip
    HIP_RIGHT = 2   # Right hip
    KNEE_LEFT = 4   # Left knee
    KNEE_RIGHT = 5  # Right knee
    ANKLE_LEFT = 7  # Left ankle
    ANKLE_RIGHT = 8 # Right ankle
    
    # Return all False if there are not enough joints
    if joints3d.shape[1] <= max(HIP_LEFT, HIP_RIGHT, KNEE_LEFT, KNEE_RIGHT, ANKLE_LEFT, ANKLE_RIGHT):
        return np.zeros_like(candidate_mask, dtype=bool)
    
    kneel_mask = np.zeros_like(candidate_mask, dtype=bool)
    
    for i in np.where(candidate_mask)[0]:
        # Get the relevant joints
        left_hip = joints3d[i, HIP_LEFT]
        right_hip = joints3d[i, HIP_RIGHT]
        left_knee = joints3d[i, KNEE_LEFT]
        right_knee = joints3d[i, KNEE_RIGHT]
        left_ankle = joints3d[i, ANKLE_LEFT]
        right_ankle = joints3d[i, ANKLE_RIGHT]
        
        # Compute hip-center height
        hip_center_z = (left_hip[2] + right_hip[2]) / 2
        
        # Compute knee heights
        left_knee_z = left_knee[2]
        right_knee_z = right_knee[2]
        
        # Compute ankle heights
        left_ankle_z = left_ankle[2]
        right_ankle_z = right_ankle[2]
        
        # Kneeling features:
        # 1. At least one knee is close to the ground
        # 2. Knee height is clearly lower than hip height
        # 3. Ankles may be near the ground or slightly raised
        
        knee_ground_thresh = 0.3  # Threshold for knees being near the ground
        hip_knee_ratio_thresh = 0.6  # Threshold for knee height relative to hip height
        
        # Check whether at least one knee is close to the ground
        knee_near_ground = (left_knee_z < knee_ground_thresh) or (right_knee_z < knee_ground_thresh)
        
        # Check the knee-to-hip height ratio
        if hip_center_z > 0:  # Avoid division by zero
            left_knee_ratio = left_knee_z / hip_center_z
            right_knee_ratio = right_knee_z / hip_center_z
            knee_low_ratio = (left_knee_ratio < hip_knee_ratio_thresh) or (right_knee_ratio < hip_knee_ratio_thresh)
        else:
            knee_low_ratio = False
        
        # Additional check: thighs are usually vertical or nearly vertical when kneeling
        # Compute thigh vectors from hip to knee
        left_thigh = left_knee - left_hip
        right_thigh = right_knee - right_hip
        
        # Compute the angle between the thighs and the vertical direction
        vertical = np.array([0, 0, -1])  # Downward vertical vector
        
        def angle_with_vertical(vector):
            if np.linalg.norm(vector) < 1e-6:
                return 90  # Return 90 degrees for a zero-length vector
            cos_angle = np.dot(vector, vertical) / np.linalg.norm(vector)
            cos_angle = np.clip(cos_angle, -1, 1)
            return np.degrees(np.arccos(cos_angle))
        
        left_thigh_angle = angle_with_vertical(left_thigh)
        right_thigh_angle = angle_with_vertical(right_thigh)
        
        # When kneeling, thighs point downward, so their angle to the upward z-axis is large
        thigh_downward_thresh = 45.0  # Threshold for downward thigh tilt
        # Kneeling thighs should point downward relative to the upward z-axis
        thigh_downward = (left_thigh_angle > (180 - thigh_downward_thresh)) or (right_thigh_angle > (180 - thigh_downward_thresh))
        
        # Final decision: knee near ground AND knee lower than hip AND thigh points downward
        if knee_near_ground and knee_low_ratio and thigh_downward:
            kneel_mask[i] = True
    
    return kneel_mask

def detect_issues(trans, joints3d=None, global_orient=None,
                  airborne_z_thresh=1.3, sitting_z_thresh=0.4,
                  airborne_frame_ratio=0.3, sitting_frame_ratio=0.3,
                  contact_z_thresh=0.15, contact_miss_ratio=0.5,
                  orientation_jump_thresh=30.0, orientation_acc_thresh=20.0,
                  translation_jump_thresh=0.3, translation_acc_thresh=0.2,
                  initial_tilt_thresh=60.0, ignore_sitting=False):  # Added threshold for initial tilt detection
    """
    Detect potential motion quality issues: airborne, sitting, missing floor contact, 
    orientation jumps, translation jumps, pose abnormalities, motion smoothness, 
    trembling, ground penetration, initial tilting, and kneeling.
    """
    issues = []
    issues_idx = 1000000

    if trans.shape[0] == 0:
        return issues, issues_idx

    joints3d -= joints3d[0:1, 0:1, :].reshape(1, 1, 3)  # Center the joints to the first frame
    joints3d[:, :, 2] -= joints3d[:, :, 2].min(keepdims=True)  # Adjust Z axis to start from 0 based on all frames
    trans[:, 2] = joints3d[:, 0, 2]  # Adjust Z axis to start from 0 based on all frames

    z = trans[:, 2]
    N = z.shape[0]

    # # -- Initial orientation tilt detection --
    # if global_orient is not None:
    #     has_initial_tilt = detect_initial_tilt(global_orient, joints3d=joints3d, tilt_thresh=initial_tilt_thresh)
    #     if has_initial_tilt:
    #         issues.append("initial_tilt")

    # -- Ground penetration detection (highest priority) --
    has_penetration, penetration_idx = detect_penetration(joints3d, penetration_thresh=-0.2)
    if has_penetration:
        issues.append("ground_penetration")
        issues_idx = min(issues_idx, penetration_idx)

    # -- Abnormal pose detection --
    has_abnormal_pose, abnormal_idx = detect_pose_abnormalities(joints3d)
    if has_abnormal_pose:
        issues.append("abnormal_pose")
        issues_idx = min(issues_idx, abnormal_idx)

    # -- Airborne and Sitting Detection --
    airborne_mask = z > airborne_z_thresh
    sitting_mask = z < sitting_z_thresh

    airborne_ratio = airborne_mask.sum() / N
    sitting_ratio = sitting_mask.sum() / N

    if airborne_ratio > airborne_frame_ratio:
        first_idx = np.where(airborne_mask)[0][0]
        issues.append("airborne")
        issues_idx = min(issues_idx, first_idx)

    if not ignore_sitting and sitting_ratio > sitting_frame_ratio:
        if joints3d is not None:
            # Exclude squatting
            squat_mask = is_squatting(joints3d, sitting_mask)
            # Exclude kneeling
            kneel_mask = is_kneeling(joints3d, sitting_mask)
            # True sitting excludes both squatting and kneeling
            true_sitting_mask = sitting_mask & (~squat_mask) & (~kneel_mask)
            true_sitting_ratio = true_sitting_mask.sum() / N
            if true_sitting_ratio > sitting_frame_ratio:
                first_idx = np.where(true_sitting_mask)[0][0]
                issues.append("sitting")
                issues_idx = min(issues_idx, first_idx)
        else:
            first_idx = np.where(sitting_mask)[0][0]
            issues.append("sitting")
            issues_idx = min(issues_idx, first_idx)

    # -- Ground contact detection (improved version) --
    if joints3d is not None:
        # Detect contact for all joints
        # Get Z coordinates for all joints with shape (N, num_joints)
        all_joints_z = joints3d[:, :, 2]  # (N, J)
        
        # Check whether each joint touches the ground
        all_joints_contact = all_joints_z < contact_z_thresh  # (N, J)
        
        # Check whether any joint touches the ground in each frame
        any_contact_per_frame = np.any(all_joints_contact, axis=1)  # (N,) - whether any joint touches the ground
        
        # Compute the ratio of frames with contact
        contact_ratio = any_contact_per_frame.sum() / N
        
        # Flag the sequence if most frames have no ground contact at all
        if contact_ratio < (1 - contact_miss_ratio):
            first_no_contact_idx = np.where(~any_contact_per_frame)[0][0] if np.any(~any_contact_per_frame) else 0
            issues.append("no_ground_contact")
            issues_idx = min(issues_idx, first_no_contact_idx)

    # -- Trembling detection --
    has_trembling, trembling_idx = detect_trembling(joints3d)
    if has_trembling:
        issues.append("trembling")
        issues_idx = min(issues_idx, trembling_idx)

    # -- Motion smoothness detection --
    has_rough_motion, rough_idx = detect_motion_smoothness(trans, joints3d)
    if has_rough_motion:
        issues.append("rough_motion")
        issues_idx = min(issues_idx, rough_idx)

    # -- Orientation jump detection (improved version) --
    if global_orient is not None:
        try:
            if global_orient.shape[-1] == 3:
                from scipy.spatial.transform import Rotation as R
                rotmat = R.from_rotvec(global_orient.reshape(-1, 3)).as_matrix()
            else:
                rotmat = global_orient

            if rotmat.shape[0] > 1:
                relative_rot = np.matmul(rotmat[:-1].transpose(0, 2, 1), rotmat[1:])
                trace_vals = np.trace(relative_rot, axis1=1, axis2=2)
                # Keep the trace values within the valid range
                trace_vals = np.clip(trace_vals, -3, 3)
                relative_angle = np.arccos(np.clip((trace_vals - 1) / 2, -1, 1))
                relative_angle_deg = np.degrees(relative_angle)

                if (relative_angle_deg > orientation_jump_thresh).any():
                    first_idx = np.where(relative_angle_deg > orientation_jump_thresh)[0][0]
                    issues.append("orientation_jump")
                    issues_idx = min(issues_idx, first_idx)

                if len(relative_angle_deg) > 1:
                    angle_diff = np.diff(relative_angle_deg)
                    if (np.abs(angle_diff) > orientation_acc_thresh).any():
                        first_idx = np.where(np.abs(angle_diff) > orientation_acc_thresh)[0][0]
                        issues.append("orientation_acc_jump")
                        issues_idx = min(issues_idx, first_idx)
        except Exception as e:
            print(f"Warning: Error in orientation analysis: {e}")

    # # frozeon frames detection
    # is_frozen, frozen_idx = detect_frozen_frames(trans, joints3d=joints3d)
    # if is_frozen:
    #     issues.append("frozen_frames")

    # # -- Speed abnormalities detection (improved version) --
    # speed_issue, speed_idx = detect_speed_abnormalities(trans, joints3d=joints3d)
    # if speed_issue:
    #     issues.append("speed_abnormality")
    
    # -- Center-of-mass shift detection (improved version) --
    com_issue, com_idx = detect_center_of_mass_shift(joints3d)
    if not ignore_sitting and com_issue:
        issues.append("center_of_mass_shift")
        issues_idx = min(issues_idx, com_idx)

    # -- Translation jump detection (improved version) --
    if N > 1:
        trans_diff = np.linalg.norm(trans[1:] - trans[:-1], axis=1)  # (N-1,)
        if (trans_diff > translation_jump_thresh).any():
            first_idx = np.where(trans_diff > translation_jump_thresh)[0][0]
            issues.append("translation_jump")
            issues_idx = min(issues_idx, first_idx)

        # -- Translation Acceleration Detection --
        if len(trans_diff) > 1:
            trans_acc = np.abs(np.diff(trans_diff))  # (N-2,)
            if (trans_acc > translation_acc_thresh).any():
                first_idx = np.where(trans_acc > translation_acc_thresh)[0][0]
                issues.append("translation_acc_jump")
                issues_idx = min(issues_idx, first_idx)

    return issues, issues_idx

# Helper function: batch-detect issues across multiple sequences
def batch_detect_issues(sequences, **kwargs):
    """
    Batch-detect issues in multiple motion sequences.
    
    Args:
        sequences: List of dict, each containing 'trans', 'joints3d', 'global_orient'
        **kwargs: Parameters for detect_issues function
    
    Returns:
        List of (issue_type, frame_idx) tuples
    """
    results = []
    for i, seq in enumerate(sequences):
        trans = seq.get('trans')
        joints3d = seq.get('joints3d')
        global_orient = seq.get('global_orient')
        
        issue_type, frame_idx = detect_issues(trans, joints3d, global_orient, **kwargs)
        results.append((issue_type, frame_idx, i))  # Include the sequence index
    
    return results
