import warnings
warnings.filterwarnings("ignore")
import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
import argparse
import os.path as osp
from glob import glob
from collections import defaultdict

import cv2
import torch
import joblib
import numpy as np
from loguru import logger
from progress.bar import Bar

from configs.config import get_cfg_defaults
from lib.data.datasets import CustomDataset
from lib.utils.imutils import avg_preds
from lib.utils.transforms import matrix_to_axis_angle
from lib.models import build_network, build_body_model
from lib.models.preproc.detector import DetectionModel
from lib.models.preproc.extractor import FeatureExtractor
from lib.models.smplify import TemporalSMPLify
from lib.utils.transforms import rotation_6d_to_matrix, matrix_to_rotation_6d, axis_angle_to_matrix, matrix_to_axis_angle
import time 

try: 
    from lib.models.preproc.slam import SLAMModel
    _run_global = True
except: 
    logger.info('DPVO is not properly installed. Only estimate in local coordinates !')
    _run_global = False


def optimize_foot_height(smpl, pred, contact_threshold=0.5, n_iter=100, lr=0.01, 
                         lambda_delta=1.0, mu_smooth=0.5, verbose=True):
    """
    Optimize root height and rotation to make contact feet touch the ground.
    
    Args:
        smpl: SMPL body model
        pred: Dictionary containing prediction results with keys:
            - 'poses_body': Body poses (T, 23, 3, 3) in rotation matrix
            - 'poses_root_world': Root orientation in world coordinates (T, 3, 3)
            - 'trans_world': Root translation in world coordinates (T, 3)
            - 'betas': Shape parameters (10,)
            - 'contact': Contact labels (T, 4) for [left_ankle, right_ankle, left_toe, right_toe]
        contact_threshold: Threshold for contact detection (default: 0.5)
        n_iter: Number of optimization iterations
        lr: Learning rate
        lambda_delta: Weight for regularization term (penalize large changes)
        mu_smooth: Weight for smoothness term
        verbose: Whether to print optimization progress
        
    Returns:
        optimized_pred: Dictionary with optimized root poses and translations
    """
    device = pred['poses_body'].device
    T = pred['poses_body'].shape[0]
    
    # Extract original data
    body_pose = pred['poses_body'].clone()  # Should be (T, 23, 3, 3)
    root_orient_world = pred['poses_root_world'].clone()  # Should be (T, 3, 3)

    trans_world = pred['trans_world'].clone()  # (T, 3)
    betas = pred['betas'].clone()  # (1, 10) or (10,)
    
    # Handle body_pose shape
    if body_pose.dim() == 5:
        # If (1, T, 23, 3, 3), squeeze batch dimension
        body_pose = body_pose.squeeze(0)
    
    # Handle different input shapes for root_orient_world
    if root_orient_world.dim() == 2:
        # If (T*3, 3) or similar, need to reshape
        root_orient_world = root_orient_world.reshape(T, 3, 3)
    elif root_orient_world.dim() == 4:
        # If (1, T, 3, 3), squeeze batch dimension
        root_orient_world = root_orient_world.squeeze(0)
    
    if verbose:
        logger.info(f"Input shapes - body_pose: {body_pose.shape}, root_orient: {root_orient_world.shape}, "
                   f"trans_world: {trans_world.shape}, betas: {betas.shape}")
    
    # Handle trans_world shape
    if trans_world.dim() == 3:
        # If (1, T, 3), squeeze batch dimension
        trans_world = trans_world.squeeze(0)

    if betas.dim() == 1:
        betas = betas.unsqueeze(0)
    if betas.dim() == 2 and betas.shape[0] == 1:
        # If (1, 10), repeat for all frames
        betas = betas.repeat(T, 1)
    betas = betas.reshape(T, -1)  # (T, 10)
    contact = pred['contact'].clone()  # (T, 4)
    
    # Handle contact shape
    if contact.dim() == 3:
        # If (1, T, 4), squeeze batch dimension
        contact = contact.squeeze(0)
    
    # Create contact mask (frames where any foot is in contact)
    contact_mask = (contact > contact_threshold).float()  # (T, 4)
    has_contact = contact_mask.sum(dim=-1) > 0  # (T,)
    
    if has_contact.sum() == 0:
        logger.warning("No contact detected, skipping foot height optimization")
        return pred
    
    # Initialize optimizable parameters
    # We optimize root height offset and root rotation adjustment
    root_height_offset = torch.zeros(T, 1, device=device, requires_grad=True)
    root_rot_adjust = torch.zeros(T, 3, device=device, requires_grad=True)  # axis-angle
    
    # Store original values for regularization
    original_trans_world = trans_world.clone()
    original_root_orient = root_orient_world.clone()
    
    # Setup optimizer
    optimizer = torch.optim.Adam([root_height_offset, root_rot_adjust], lr=lr)
    
    if verbose:
        logger.info(f"Starting foot height optimization for {T} frames, {has_contact.sum().item()} frames have contact")
    
    for iteration in range(n_iter):
        optimizer.zero_grad()
        
        # Apply adjustments
        # 1. Apply root rotation adjustment (small rotation around x and z axes)
        rot_adjust_mat = axis_angle_to_matrix(root_rot_adjust)  # (T, 3, 3)
        adjusted_root_orient = torch.bmm(rot_adjust_mat, root_orient_world)  # (T, 3, 3)
        
        # 2. Apply height offset (only Y axis in world coordinates)
        adjusted_trans_world = trans_world.clone()
        adjusted_trans_world[:, 1] += root_height_offset.squeeze(-1)  # Adjust Y (height)
        
        # Forward SMPL to get feet positions
        full_pose = torch.cat([adjusted_root_orient.reshape(T, 1, 3, 3), 
                               body_pose], dim=1)  # (T, 24, 3, 3)
        
        smpl_output = smpl.get_output(
            body_pose=body_pose.reshape(-1, 23, 3, 3),
            global_orient=adjusted_root_orient.reshape(-1, 1, 3, 3),
            betas=betas,
            pose2rot=False
        )
        
        # Get feet positions in world coordinates
        # feet: (T, 4, 3) -> [left_ankle, right_ankle, left_toe, right_toe]
        feet_local = smpl_output.feet.reshape(T, 4, 3)
        
        # Transform feet to world coordinates
        # feet_world = R @ feet_local + trans_world
        feet_world = torch.bmm(
            adjusted_root_orient,  # (T, 3, 3)
            feet_local.transpose(1, 2)  # (T, 3, 4)
        ).transpose(1, 2) + adjusted_trans_world.unsqueeze(1)  # (T, 4, 3)
        
        # Find global ground level (minimum Y across all contact feet)
        contact_feet_y = feet_world[:, :, 1]  # (T, 4) - Y coordinates of all feet
        contact_feet_y_masked = contact_feet_y.clone()
        contact_feet_y_masked[contact_mask == 0] = float('inf')
        ground_y = contact_feet_y_masked[contact_feet_y_masked != float('inf')].min()
        
        # Loss 1: Contact feet should be close to ground
        contact_loss = ((feet_world[:, :, 1] - ground_y) ** 2 * contact_mask).sum() / (contact_mask.sum() + 1e-8)
        
        # Loss 2: Regularization - penalize large changes from original
        height_reg = (root_height_offset ** 2).mean()
        rot_reg = (root_rot_adjust ** 2).mean()
        delta_loss = lambda_delta * (height_reg + rot_reg)
        
        # Loss 3: Smoothness - penalize abrupt changes in trajectory
        if T > 1:
            height_smooth = ((root_height_offset[1:] - root_height_offset[:-1]) ** 2).mean()
            rot_smooth = ((root_rot_adjust[1:] - root_rot_adjust[:-1]) ** 2).mean()
            smooth_loss = mu_smooth * (height_smooth + rot_smooth)
        else:
            smooth_loss = 0.0
        
        # Total loss
        total_loss = 10000*contact_loss + delta_loss + 1000*smooth_loss
        
        # Backward and optimize
        total_loss.backward()
        optimizer.step()
        
        if verbose and (iteration % 20 == 0 or iteration == n_iter - 1):
            logger.info(f"Iter {iteration:3d}/{n_iter}: Loss={total_loss.item():.6f} "
                       f"(contact={contact_loss.item():.6f}, delta={delta_loss.item():.6f}, "
                       f"smooth={smooth_loss.item() if isinstance(smooth_loss, torch.Tensor) else smooth_loss:.6f}), "
                       f"ground_y={ground_y.item():.4f}")
    
    # Apply final adjustments
    with torch.no_grad():
        rot_adjust_mat = axis_angle_to_matrix(root_rot_adjust)
        optimized_root_orient = torch.bmm(rot_adjust_mat, root_orient_world)
        optimized_trans_world = trans_world.clone()
        optimized_trans_world[:, 1] += root_height_offset.squeeze(-1)
    
    # Update prediction dictionary
    optimized_pred = pred.copy()
    optimized_pred['poses_root_world'] = optimized_root_orient
    optimized_pred['trans_world'] = optimized_trans_world
    
    if verbose:
        height_change = root_height_offset.abs().mean().item()
        rot_change = root_rot_adjust.abs().mean().item()
        logger.info(f"Optimization complete. Avg height change: {height_change:.4f}m, "
                   f"Avg rotation change: {rot_change:.4f} rad")
    
    return optimized_pred


class wham_class:
    def __init__(self, output_pth='output/demo', run_global=True, save_pkl=True, visualize=False, run_smplify=False, optimize_foot=True):
        cfg = get_cfg_defaults()
        cfg.merge_from_file('configs/yamls/demo.yaml')
        
        logger.info(f'GPU name -> {torch.cuda.get_device_name()}')
        logger.info(f'GPU feat -> {torch.cuda.get_device_properties("cuda")}')    
        
        # ========= Load WHAM ========= #
        smpl_batch_size = cfg.TRAIN.BATCH_SIZE * cfg.DATASET.SEQLEN
        smpl = build_body_model(cfg.DEVICE, smpl_batch_size)
        network = build_network(cfg, smpl)
        network.eval()

        self.detector = DetectionModel(cfg.DEVICE.lower())
        self.extractor = FeatureExtractor(cfg.DEVICE.lower(), cfg.FLIP_EVAL)
        
        self.cfg = cfg
        self.network = network
        self.smpl = smpl

        # Whether or not estimating motion in global coordinates
        self.run_global = run_global and _run_global
        self.save_pkl = save_pkl
        self.visualize = visualize
        self.run_smplify = run_smplify
        self.optimize_foot = optimize_foot
        self.output_pth = output_pth

    def run(self, 
            video, 
            calib=None):    
        
        cfg = self.cfg
        network = self.network
        smpl = self.smpl
        run_global = self.run_global
        save_pkl = self.save_pkl
        visualize = self.visualize
        run_smplify = self.run_smplify
        optimize_foot = self.optimize_foot
        detector = self.detector
        extractor = self.extractor
        
        start_time = time.time()

        # Output folder
        sequence = '.'.join(video.split('/')[-1].split('.')[:-1])
        output_pth = osp.join(self.output_pth, sequence)
        os.makedirs(output_pth, exist_ok=True)

        cap = cv2.VideoCapture(video)
        assert cap.isOpened(), f'Faild to load video file {video}'
        fps = cap.get(cv2.CAP_PROP_FPS)
        length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width, height = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        
        # Preprocess
        self.detector.initialize_tracking()
        with torch.no_grad():
            if not (osp.exists(osp.join(output_pth, 'tracking_results.pth')) and 
                    osp.exists(osp.join(output_pth, 'slam_results.pth'))):
                
                if run_global: slam = SLAMModel(video, output_pth, width, height, calib)
                else: slam = None
                
                bar = Bar('Preprocess: 2D detection and SLAM', fill='#', max=length)
                while (cap.isOpened()):
                    flag, img = cap.read()
                    if not flag: break
                    
                    # 2D detection and tracking
                    detector.track(img, fps, length)
                    
                    # SLAM
                    if slam is not None: 
                        slam.track()
                    
                    bar.next()

                tracking_results = detector.process(fps)
                
                if slam is not None: 
                    slam_results = slam.process()
                else:
                    slam_results = np.zeros((length, 7))
                    slam_results[:, 3] = 1.0    # Unit quaternion
            
                # Extract image features
                # TODO: Merge this into the previous while loop with an online bbox smoothing.
                tracking_results = extractor.run(video, tracking_results)
                logger.info('Complete Data preprocessing!')
                
                # Save the processed data
                joblib.dump(tracking_results, osp.join(output_pth, 'tracking_results.pth'))
                joblib.dump(slam_results, osp.join(output_pth, 'slam_results.pth'))
                logger.info(f'Save processed data at {output_pth}')
            
            # If the processed data already exists, load the processed data
            else:
                tracking_results = joblib.load(osp.join(output_pth, 'tracking_results.pth'))
                slam_results = joblib.load(osp.join(output_pth, 'slam_results.pth'))
                logger.info(f'Already processed data exists at {output_pth} ! Load the data .')
        
        # Build dataset
        dataset = CustomDataset(cfg, tracking_results, slam_results, width, height, fps)
        
        # run WHAM
        results = defaultdict(dict)
        
        n_subjs = len(dataset)
        for subj in range(n_subjs):

            with torch.no_grad():
                if cfg.FLIP_EVAL:
                    # Forward pass with flipped input
                    flipped_batch = dataset.load_data(subj, True)
                    _id, x, inits, features, mask, init_root, cam_angvel, frame_id, kwargs = flipped_batch
                    if frame_id.shape[0] < 60:
                        continue
                    flipped_pred = network(x, inits, features, mask=mask, init_root=init_root, cam_angvel=cam_angvel, return_y_up=True, **kwargs)
                    
                    # Forward pass with normal input
                    batch = dataset.load_data(subj)
                    _id, x, inits, features, mask, init_root, cam_angvel, frame_id, kwargs = batch
                    pred = network(x, inits, features, mask=mask, init_root=init_root, cam_angvel=cam_angvel, return_y_up=True, **kwargs)
                    
                    # Merge two predictions
                    flipped_pose, flipped_shape = flipped_pred['pose'].squeeze(0), flipped_pred['betas'].squeeze(0)
                    pose, shape = pred['pose'].squeeze(0), pred['betas'].squeeze(0)
                    flipped_pose, pose = flipped_pose.reshape(-1, 24, 6), pose.reshape(-1, 24, 6)
                    avg_pose, avg_shape = avg_preds(pose, shape, flipped_pose, flipped_shape)
                    avg_pose = avg_pose.reshape(-1, 144)
                    avg_contact = (flipped_pred['contact'][..., [2, 3, 0, 1]] + pred['contact']) / 2
                    
                    # Refine trajectory with merged prediction
                    network.pred_pose = avg_pose.view_as(network.pred_pose)
                    network.pred_shape = avg_shape.view_as(network.pred_shape)
                    network.pred_contact = avg_contact.view_as(network.pred_contact)
                    output = network.forward_smpl(**kwargs)
                    pred = network.refine_trajectory(output, cam_angvel, return_y_up=True)
                
                else:
                    # data
                    batch = dataset.load_data(subj)
                    _id, x, inits, features, mask, init_root, cam_angvel, frame_id, kwargs = batch
                    
                    # inference
                    pred = network(x, inits, features, mask=mask, init_root=init_root, cam_angvel=cam_angvel, return_y_up=True, **kwargs)
            
            # if False:
            if run_smplify:
                smplify = TemporalSMPLify(smpl, img_w=width, img_h=height, device=cfg.DEVICE)
                input_keypoints = dataset.tracking_results[_id]['keypoints']
                pred = smplify.fit(pred, input_keypoints, **kwargs)
                
                with torch.no_grad():
                    network.pred_pose = pred['pose']
                    network.pred_shape = pred['betas']
                    network.pred_cam = pred['cam']
                    output = network.forward_smpl(**kwargs)
                    pred = network.refine_trajectory(output, cam_angvel, return_y_up=True)
            
            # Optimize foot height using contact information
            if run_global and optimize_foot:
                pred = optimize_foot_height(
                    smpl=smpl,
                    pred=pred,
                    contact_threshold=0.5,
                    n_iter=100,
                    lr=0.01,
                    lambda_delta=1.0,
                    mu_smooth=0.5,
                    verbose=True
                )
                logger.info("Foot height optimization completed successfully")
                


            # ========= Store results ========= #
            pred_body_pose = matrix_to_axis_angle(pred['poses_body']).cpu().numpy().reshape(-1, 69)
            pred_root = matrix_to_axis_angle(pred['poses_root_cam']).cpu().numpy().reshape(-1, 3)
            pred_root_world = matrix_to_axis_angle(pred['poses_root_world']).cpu().numpy().reshape(-1, 3)
            pred_pose = np.concatenate((pred_root, pred_body_pose), axis=-1)
            pred_pose_world = np.concatenate((pred_root_world, pred_body_pose), axis=-1)
            pred_trans = (pred['trans_cam'] - network.output.offset).cpu().numpy()
            
            results[_id]['pose'] = pred_pose
            results[_id]['trans'] = pred_trans
            results[_id]['pose_world'] = pred_pose_world
            results[_id]['trans_world'] = pred['trans_world'].cpu().squeeze(0).numpy()
            results[_id]['betas'] = pred['betas'].cpu().squeeze(0).numpy()
            results[_id]['verts'] = (pred['verts_cam'] + pred['trans_cam'].unsqueeze(1)).cpu().numpy()
            results[_id]['frame_ids'] = frame_id
            results[_id]['fps'] = fps
        
        if save_pkl:
            joblib.dump(results, osp.join(output_pth, f"wham_output.pkl"))
        
        end_time = time.time()  
        elapsed_time = end_time - start_time  
        print(f"excution time: {elapsed_time:.2f} s")

        # Visualize
        if visualize:
            from lib.vis.run_vis import run_vis_on_demo
            with torch.no_grad():
                run_vis_on_demo(cfg, video, results, output_pth, network.smpl, vis_global=run_global)

        return results, tracking_results, slam_results
    
if __name__ == "__main__":
    test = wham_class(visualize=True, run_smplify=False, optimize_foot=False)
    test.run('video_datasets/output_temp_test/video3/final_overlay_mode0.mp4')