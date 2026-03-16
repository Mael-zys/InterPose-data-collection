import warnings
warnings.filterwarnings("ignore")
import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
sys.setrecursionlimit(10000)  # for dpvo

import gc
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
from lib.utils.transforms import matrix_to_axis_angle, axis_angle_to_matrix, rot6d_to_rotmat
from lib.models import build_network, build_body_model
from lib.models.preproc.detector import DetectionModel
from lib.models.preproc.extractor import FeatureExtractor
from lib.models.preproc.run_slam import run_slam
from lib.models.smplify import TemporalSMPLify
import time 
from hamer.datasets.hamer_data_process import hamer_data_process
from hamer.utils.renderer import cam_crop_to_full
from hamer.datasets.utils import expand_to_aspect_ratio
import smplx
from utils.search_and_download_video import get_projected_bbox
from utils.smooth_smplx_params import local_to_global_rotation, global_to_local_rotation

try: 
    from lib.models.preproc.slam import SLAMModel
    _run_global = True
except: 
    logger.info('DPVO is not properly installed. Only estimate in local coordinates !')
    _run_global = False


from hamer.configs import CACHE_DIR_HAMER
from hamer.models import HAMER, download_models, load_hamer, DEFAULT_CHECKPOINT

import signal
import psutil

def kill_all_children():
    parent = psutil.Process(os.getpid())
    children = parent.children(recursive=True)
    for child in children:
        # print(f"Killing child process {child.pid}...")
        child.send_signal(signal.SIGKILL)

def load_video(video):
    cap = cv2.VideoCapture(video)
    assert cap.isOpened(), f'Faild to load video file {video}'
    fps = cap.get(cv2.CAP_PROP_FPS)
    length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width, height = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

    return cap, fps, length, width, height

SMPLX_PARENT = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]


class wham_hamer_class:
    def __init__(self, output_pth='output/demo', run_global=True, save_pkl=False, visualize=False, visualize_hamer=False, run_smplify=False, 
                 whole_body=True, hamer_checkpoint=DEFAULT_CHECKPOINT, rescale_factor=2.0, run_batch=True, batch_size=8, min_bbox=5000, min_velocity=0.02):
        cfg = get_cfg_defaults()
        cfg.merge_from_file('configs/yamls/demo.yaml')
        
        logger.info(f'GPU name -> {torch.cuda.get_device_name()}')
        logger.info(f'GPU feat -> {torch.cuda.get_device_properties("cuda")}')    
        
        self.run_batch = run_batch
        self.batch_size = batch_size

        # ========= Load WHAM ========= #
        self.smpl_batch_size = cfg.TRAIN.BATCH_SIZE * cfg.DATASET.SEQLEN
        smpl = build_body_model(cfg.DEVICE, self.smpl_batch_size)
        network = build_network(cfg, smpl)
        network.eval()

        # load hamer
        # Download and load checkpoints
        download_models(CACHE_DIR_HAMER)
        model, model_cfg = load_hamer(hamer_checkpoint)
        model = model.to(cfg.DEVICE.lower())
        model.eval()

        self.model = model
        self.model_cfg = model_cfg
        self.device = cfg.DEVICE.lower()
        self.rescale_factor = rescale_factor
        hands_extractor = hamer_data_process(model_cfg, rescale_factor)

        # detection
        self.detector = DetectionModel(cfg.DEVICE.lower(), whole_body=whole_body)
        self.extractor = FeatureExtractor(cfg.DEVICE.lower(), cfg.FLIP_EVAL, hands_extractor=hands_extractor)
        
        self.cfg = cfg
        self.network = network
        self.smpl = smpl
        self.slam = None

        # Whether or not estimating motion in global coordinates
        self.run_global = run_global and _run_global
        self.save_pkl = save_pkl
        self.visualize = visualize
        self.visualize_hamer = visualize_hamer
        self.run_smplify = run_smplify
        self.output_pth = output_pth

        # smplx
        smplx_model = smplx.create('_DATA/data/SMPLX_NEUTRAL.npz', 
                                model_type='smplx', gender='neutral', use_face_contour=True,
                        num_expression_coeffs=10, device=self.cfg.DEVICE, use_pca=False, flat_hand_mean=True)
        smplx_model.eval()
        smplx_model.to(self.cfg.DEVICE)
        self.smplx_model = smplx_model
        self.min_bbox = min_bbox
        self.min_velocity = min_velocity

    @torch.no_grad()
    def preprocessing(self, video, cap, fps, length, output_dir, width, height):
        if not (osp.exists(osp.join(output_dir, 'tracking_results.pth')) and 
                osp.exists(osp.join(output_dir, 'slam_results.pth'))):
            bar = Bar('Preprocess: 2D detection and SLAM', fill='#', max=length)
            img_list = []
            while (cap.isOpened()):
                flag, img = cap.read()
                if not flag: break
                
                # # 2D detection and tracking
                if self.run_batch:
                    img_list.append(img)
                
                else:    
                    self.detector.track(img, fps, length)

                    # SLAM
                    if self.slam is not None: 
                        self.slam.track()
                
                bar.next()

            if self.run_batch:
                self.detector.track_batch(img_list, fps, length, batch_size=self.batch_size)
                # gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            
            tracking_results = self.detector.process(fps, hands=True)

            if self.slam is not None: 
                slam_results = self.slam.process()
            elif self.run_global and self.run_batch:
                dpvo_cfg = 'third-party/DPVO/config/default.yaml'
                dpvo_ckpt = 'checkpoints/dpvo.pth'
                slam_results = run_slam(np.stack(img_list,axis=0), width, height, calib=None, stride=1, skip=0, buffer=2048*4,
                                dpvo_cfg=dpvo_cfg, dpvo_ckpt=dpvo_ckpt)[0]
                # gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            else:
                slam_results = np.zeros((length, 7))
                slam_results[:, 3] = 1.0    # Unit quaternion

            # Extract image features
            # TODO: Merge this into the previous while loop with an online bbox smoothing.
            if self.run_batch:
                tracking_results = self.extractor.run_batch(video, tracking_results, batch_size=self.batch_size)
            else:
                tracking_results = self.extractor.run(video, tracking_results)

            # Save the processed data
            if self.save_pkl:
                joblib.dump(tracking_results, osp.join(output_dir, 'tracking_results.pth'))
                joblib.dump(slam_results, osp.join(output_dir, 'slam_results.pth'))
        
        # If the processed data already exists, load the processed data
        else:
            tracking_results = joblib.load(osp.join(output_dir, 'tracking_results.pth'))
            slam_results = joblib.load(osp.join(output_dir, 'slam_results.pth'))

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        return tracking_results, slam_results
    
    @torch.no_grad()
    def inference(self, tracking_results, slam_results, width, height, fps, output_pth):
        # Build dataset
        dataset = CustomDataset(self.cfg, tracking_results, slam_results, width, height, fps, self.visualize_hamer)
        
        # run WHAM
        results = defaultdict(dict)
        
        n_subjs = len(dataset)
        for subj in range(n_subjs):

            with torch.no_grad():
                if self.cfg.FLIP_EVAL:
                    # Forward pass with flipped input
                    flipped_batch = dataset.load_data(subj, True)
                    _id, x, inits, features, mask, init_root, cam_angvel, frame_id, _, _, _, _, kwargs = flipped_batch
                    if frame_id.shape[0] / fps < 60 / 30:
                        continue
                    flipped_pred = self.network(x, inits, features, mask=mask, init_root=init_root, cam_angvel=cam_angvel, return_y_up=True, **kwargs)
                    
                    # Forward pass with normal input
                    batch = dataset.load_data(subj)
                    _id, x, inits, features, mask, init_root, cam_angvel, frame_id, lfeature, rfeature, left, right, kwargs = batch
                    pred = self.network(x, inits, features, mask=mask, init_root=init_root, cam_angvel=cam_angvel, return_y_up=True, **kwargs)
                    
                    # Merge two predictions
                    flipped_pose, flipped_shape = flipped_pred['pose'].squeeze(0), flipped_pred['betas'].squeeze(0)
                    pose, shape = pred['pose'].squeeze(0), pred['betas'].squeeze(0)
                    flipped_pose, pose = flipped_pose.reshape(-1, 24, 6), pose.reshape(-1, 24, 6)
                    avg_pose, avg_shape = avg_preds(pose, shape, flipped_pose, flipped_shape)
                    avg_pose = avg_pose.reshape(-1, 144)
                    avg_contact = (flipped_pred['contact'][..., [2, 3, 0, 1]] + pred['contact']) / 2
                    
                    # Refine trajectory with merged prediction
                    self.network.pred_pose = avg_pose.view_as(self.network.pred_pose)
                    self.network.pred_shape = avg_shape.view_as(self.network.pred_shape)
                    self.network.pred_contact = avg_contact.view_as(self.network.pred_contact)
                    output = self.network.forward_smpl(**kwargs)
                    pred = self.network.refine_trajectory(output, cam_angvel, return_y_up=True)

                    left_hamer_out = self.model({'img': lfeature})
                    right_hamer_out = self.model({'img': rfeature})

                else:
                    # data
                    batch = dataset.load_data(subj)
                    _id, x, inits, features, mask, init_root, cam_angvel, frame_id, lfeature, rfeature, left, right, kwargs = batch
                    
                    # inference
                    pred = self.network(x, inits, features, mask=mask, init_root=init_root, cam_angvel=cam_angvel, return_y_up=True, **kwargs)

                    left_hamer_out = self.model({'img': lfeature})
                    right_hamer_out = self.model({'img': rfeature})
            
            # if False:
            if self.run_smplify:
                smplify = TemporalSMPLify(self.smpl, img_w=width, img_h=height, device=self.cfg.DEVICE)
                input_keypoints = dataset.tracking_results[_id]['keypoints'][:, :17]
                pred = smplify.fit(pred, input_keypoints, **kwargs)
                
                with torch.no_grad():
                    self.network.pred_pose = pred['pose']
                    self.network.pred_shape = pred['betas']
                    self.network.pred_cam = pred['cam']
                    output = self.network.forward_smpl(**kwargs)
                    pred = self.network.refine_trajectory(output, cam_angvel, return_y_up=True)
            
            # ========= Store results ========= #
            # fliping matrix for the left hand
            M = torch.diag(torch.tensor([1.0, -1.0, -1.0], dtype=torch.float32)).to(self.device).unsqueeze(0)

            # get correct global wrist rotation
            left_hand_rotmat = M @ left_hamer_out['pred_mano_params']['global_orient'].reshape(-1, 3, 3) @ M
            right_hand_rotmat = right_hamer_out['pred_mano_params']['global_orient'].reshape(-1, 3, 3)

            # get global rotation from wham results
            all_pose = torch.cat([pred['poses_root_cam'].reshape(-1, 1, 3, 3), pred['poses_body'].reshape(-1, 23, 3, 3)], dim=1)
            pred_body_pose_camera_global = local_to_global_rotation(all_pose, SMPLX_PARENT)

            # calculate local wrist rotation by using inverse of global elbow rotation
            left_hand_keyp = dataset.tracking_results[_id]['keypoints'][:,-42:-21, 2] > 0.8
            right_hand_keyp = dataset.tracking_results[_id]['keypoints'][:,-21:, 2] > 0.8

            left_hand_keyp = (left_hand_keyp.sum(axis=1) > 10) & (dataset.tracking_results[_id]['keypoints'][:, 9, 2] > 0.8)
            right_hand_keyp = (right_hand_keyp.sum(axis=1) > 10) & (dataset.tracking_results[_id]['keypoints'][:, 10, 2] > 0.8)

            # First, compute the new wrist rotations
            new_left_hand_pose = torch.bmm(pred_body_pose_camera_global[:, 18].transpose(1, 2), left_hand_rotmat)
            new_right_hand_pose = torch.bmm(pred_body_pose_camera_global[:, 19].transpose(1, 2), right_hand_rotmat)

            # Convert left_hand_keyp and right_hand_keyp (numpy arrays) to torch tensors
            left_hand_mask = torch.from_numpy(left_hand_keyp).to(all_pose.device).bool()
            right_hand_mask = torch.from_numpy(right_hand_keyp).to(all_pose.device).bool()

            # Update the left wrist rotation only if the left hand keypoints are reliable
            all_pose[left_hand_mask, 20] = new_left_hand_pose[left_hand_mask]
            # Update the right wrist rotation only if the right hand keypoints are reliable
            all_pose[right_hand_mask, 21] = new_right_hand_pose[right_hand_mask]

            # get final results
            pred_body_pose = matrix_to_axis_angle(all_pose[:,1:]).reshape(-1, 69).cpu().numpy()
            pred_root = matrix_to_axis_angle(pred['poses_root_cam']).cpu().numpy().reshape(-1, 3)
            pred_root_world = matrix_to_axis_angle(pred['poses_root_world']).cpu().numpy().reshape(-1, 3)
            pred_pose = np.concatenate((pred_root, pred_body_pose), axis=-1)
            pred_pose_world = np.concatenate((pred_root_world, pred_body_pose), axis=-1)
            # pred_trans = (pred['trans_cam'] - self.network.output.offset).cpu().numpy()
            pred_trans = pred['trans_cam'].cpu().numpy()
            
            focal_length = (width ** 2 + height ** 2) ** 0.5
            bboxes = np.array(get_projected_bbox((pred['verts_cam'] + pred['trans_cam'].unsqueeze(1)).cpu().numpy(), focal_length=focal_length, 
                                        img_size=(height,width), frame_ids=None, flip_y=False))
            
            if self.min_bbox > 0:
                    x1 = bboxes[:, 0]
                    y1 = bboxes[:, 1]
                    x2 = bboxes[:, 2]
                    y2 = bboxes[:, 3]
                    box_width = (x2 - x1).max()
                    box_height = (y2 - y1).max()

                    if box_width * box_height < self.min_bbox:
                        continue
            
            if self.min_velocity > 0:
                # to torch tensor
                tt = lambda x: torch.from_numpy(x).float().to(self.device)
                batch_size = pred_pose_world.shape[0]
                global_output = self.smplx_model(
                    body_pose=tt(pred_pose_world[:, 3:66].reshape(batch_size, 21, 3)), 
                    global_orient=tt(pred_pose_world[:, :3].reshape(batch_size, 3)),
                    betas=pred['betas'].reshape(batch_size, 10),
                    transl=tt(np.zeros((batch_size, 3))),

                    left_hand_pose=tt(np.zeros((batch_size, 15, 3))),
                    right_hand_pose=tt(np.zeros((batch_size, 15, 3))),

                    expression=tt(np.zeros((batch_size, 10))),
                    jaw_pose=tt(np.zeros((batch_size, 3))),
                    leye_pose=tt(np.zeros((batch_size, 3))),
                    reye_pose=tt(np.zeros((batch_size, 3))),
                )
                # calculate smplx offsets
                joints = global_output.joints.cpu().numpy()[:, :22, :].reshape(batch_size, -1, 3)  # (T, 22, 3)
                velocity = np.linalg.norm(np.diff(joints, axis=0), axis=-1)  # (T-1, 22)
                velocity_sum = np.max(velocity, axis=-1).sum()  # (T-1,)
                final_velocity = velocity_sum / fps
                
                if final_velocity < self.min_velocity:
                    continue
                        
            results[_id]['bboxes'] = bboxes
            results[_id]['pose'] = pred_pose
            results[_id]['trans'] = pred_trans
            results[_id]['pose_world'] = pred_pose_world
            results[_id]['trans_world'] = pred['trans_world'].cpu().squeeze(0).numpy()
            results[_id]['betas'] = pred['betas'].cpu().squeeze(0).numpy()
            # results[_id]['verts'] = (pred['verts_cam'] + pred['trans_cam'].unsqueeze(1)).cpu().numpy()
            results[_id]['frame_ids'] = frame_id
            results[_id]['fps'] = fps

            left_hand = matrix_to_axis_angle(left_hamer_out['pred_mano_params']['hand_pose']).cpu().numpy().reshape(-1, 45)
            right_hand = matrix_to_axis_angle(right_hamer_out['pred_mano_params']['hand_pose']).cpu().numpy().reshape(-1, 45)

            left_hand[:,1::3] *= -1
            left_hand[:,2::3] *= -1

            results[_id]['left_hand_pose'] = left_hand
            results[_id]['right_hand_pose'] = right_hand

            if self.visualize_hamer:
                img_size = torch.from_numpy(np.array([width, height])).to(left_hamer_out['pred_cam'].device).float()
                img_size = img_size.unsqueeze(0).expand(left_hamer_out['pred_cam'].shape[0], 2)
                BBOX_SHAPE = self.model_cfg.MODEL.get('BBOX_SHAPE', None)
                # scaled_focal_length = self.model_cfg.EXTRA.FOCAL_LENGTH / self.model_cfg.MODEL.IMAGE_SIZE * img_size.max()
                scaled_focal_length = focal_length
                # left hand
                pred_cam = left_hamer_out['pred_cam']
                pred_cam[:,1] = -1*pred_cam[:,1]
                boxes = kwargs['bbox_hands_left'][0]
                box_center = (boxes[:, 2:4] + boxes[:, 0:2]) / 2.0
                scale = self.rescale_factor * (boxes[:, 2:4] - boxes[:, 0:2]) / 200.0
                box_size = torch.from_numpy(np.array(expand_to_aspect_ratio(scale.cpu().numpy()*200, target_aspect_ratio=BBOX_SHAPE).max(axis=1))).to(left_hamer_out['pred_cam'].device)
                pred_cam_t_full = cam_crop_to_full(pred_cam, box_center, box_size, img_size, scaled_focal_length).detach().cpu().numpy()
                left_verts = left_hamer_out['pred_vertices'].detach().cpu().numpy()
                left_verts[:,:,0] = -1*left_verts[:,:,0]
                left_verts += pred_cam_t_full.reshape(-1,1,3)
                results[_id]['left_verts'] = left_verts

                # right hand
                pred_cam = right_hamer_out['pred_cam']
                boxes = kwargs['bbox_hands_right'][0]
                box_center = (boxes[:, 2:4] + boxes[:, 0:2]) / 2.0
                scale = self.rescale_factor * (boxes[:, 2:4] - boxes[:, 0:2]) / 200.0
                box_size = torch.from_numpy(np.array(expand_to_aspect_ratio(scale.cpu().numpy()*200, target_aspect_ratio=BBOX_SHAPE).max(axis=1))).to(right_hamer_out['pred_cam'].device)
                pred_cam_t_full = cam_crop_to_full(pred_cam, box_center, box_size, img_size, scaled_focal_length).detach().cpu().numpy()
                right_verts = right_hamer_out['pred_vertices'].detach().cpu().numpy() + pred_cam_t_full.reshape(-1,1,3)
                results[_id]['right_verts'] = right_verts

                results[_id]['hand_scaled_focal_length'] = scaled_focal_length

        if len(results) > 0:
            joblib.dump(results, osp.join(output_pth, f"wham_output.pkl"))
        else:
            print('empty results')

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        return results
    
    @torch.no_grad()
    def visualization(self, results, video, output_pth, out_video_name='output.mp4', title_text=None):
        tt = lambda x: torch.from_numpy(x).float().to(self.cfg.DEVICE)
        
        for _id in results.keys():
            batch_size = results[_id]['pose'].shape[0]
            
            global_output = self.smplx_model(
                body_pose=tt(results[_id]['pose'][:, 3:66].reshape(batch_size, 21, 3)), 
                global_orient=tt(results[_id]['pose'][:, :3].reshape(batch_size, 3)),
                betas=tt(results[_id]['betas'].reshape(batch_size, 10)),
                transl=tt(results[_id]['trans'].reshape(batch_size, 3)),

                left_hand_pose=tt(results[_id]['left_hand_pose'].reshape(batch_size, 15, 3)),
                right_hand_pose=tt(results[_id]['right_hand_pose'].reshape(batch_size, 15, 3)),

                expression=tt(np.zeros((batch_size, 10))),
                jaw_pose=tt(np.zeros((batch_size, 3))),
                leye_pose=tt(np.zeros((batch_size, 3))),
                reye_pose=tt(np.zeros((batch_size, 3))),
            )
            # calculate smplx offsets
            joints = global_output.joints.cpu().numpy()
            offset = joints[..., 0, :] - results[_id]['trans'].reshape(batch_size, 3)
            results[_id]['verts_smplx'] = global_output.vertices.cpu().numpy() - offset[:, None, :]

        from lib.vis.run_vis import run_vis_on_demo, run_vis_video_overlay_gt_pred
        run_vis_on_demo(self.cfg, video, results, output_pth, self.network.smpl, vis_global=self.run_global, smplx_model=self.smplx_model, 
                        out_video_name=out_video_name, title_text=title_text, visualize_hamer=self.visualize_hamer, hand_faces=self.model.mano.faces)

        run_vis_video_overlay_gt_pred(self.device, video, results, output_pth, self.network.smpl, smplx_model=self.smplx_model, 
                        out_video_name=out_video_name.replace('.mp4', '_overlay.mp4'), title_text=title_text, mode=[0, 1, 2, 3])
        # gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        
    def run(self, 
            video, 
            calib=None):    

        start_time = time.time()

        # Output folder
        sequence = '.'.join(video.split('/')[-1].split('.')[:-1])
        output_pth = osp.join(self.output_pth, sequence)
        os.makedirs(output_pth, exist_ok=True)

        cap, fps, length, width, height = load_video(video)
        
        # Preprocess
        self.detector.initialize_tracking()
        if self.run_global and not self.run_batch: self.slam = SLAMModel(video, output_pth, width, height, calib)
        
        # preprocessing to get detection, tracking, slam results and image features from video input
        tracking_results, slam_results = self.preprocessing(video, cap, fps, length, output_pth, width, height)

        results = self.inference(tracking_results, slam_results, width, height, fps, output_pth)
        
        end_time = time.time() 
        elapsed_time = end_time - start_time  
        print(f"excution time: {elapsed_time:.2f} s")

        # Visualize
        if self.visualize:
            self.visualization(results, video, output_pth)

        cap.release()
        cv2.destroyAllWindows()
        kill_all_children()

        return results, tracking_results, slam_results
    
if __name__ == "__main__":
    import os 
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    test = wham_hamer_class(visualize=True, visualize_hamer=False, run_smplify=False, save_pkl=True, run_batch=True, run_global=True)
    test.run('output/test1_part_002.mp4')