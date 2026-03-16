from __future__ import annotations

import os
import os.path as osp
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import scipy.signal as signal
from progress.bar import Bar

from ultralytics import YOLO
from mmpose.apis import (
    inference_top_down_pose_model,
    init_pose_model,
    get_track_id,
    vis_pose_result,
)
from mmpose.datasets.pipelines import Compose
import math
from lib.models.preproc.batch_detect_model import inference_top_down_pose_model_batch
ROOT_DIR = osp.abspath(f"{__file__}/../../../../")
VIT_DIR = osp.join(ROOT_DIR, "third-party/ViTPose")

VIS_THRESH = 0.3
BBOX_CONF = 0.5
TRACKING_THR = 0.1
MINIMUM_FRMAES = 60
MINIMUM_JOINTS = 6


class DetectionModel(object):
    def __init__(self, device, whole_body=False):
        
        # ViTPose
        if whole_body:
            pose_model_cfg = f'{VIT_DIR}/configs/wholebody/2d_kpt_sview_rgb_img/topdown_heatmap/coco-wholebody/ViTPose_huge_wholebody_256x192.py'
            pose_model_ckpt = './_DATA/vitpose_ckpts/vitpose+_huge/wholebody.pth'
        else:
            pose_model_cfg = osp.join(VIT_DIR, 'configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/ViTPose_huge_coco_256x192.py')
            pose_model_ckpt = osp.join(ROOT_DIR, 'checkpoints', 'vitpose-h-multi-coco.pth')

        self.pose_model = init_pose_model(pose_model_cfg, pose_model_ckpt, device=device.lower())

        # YOLO
        bbox_model_ckpt = osp.join(ROOT_DIR, 'checkpoints', 'yolov8x.pt')
        self.bbox_model = YOLO(bbox_model_ckpt)
        
        self.device = device
        self.initialize_tracking()
        
    def initialize_tracking(self, ):
        self.next_id = 0
        self.frame_id = 0
        self.pose_results_last = []
        self.tracking_results = {
            'id': [],
            'frame_id': [],
            'bbox': [],
            'keypoints': []
        }
        
    def xyxy_to_cxcys(self, bbox, s_factor=1.05):
        cx, cy = bbox[[0, 2]].mean(), bbox[[1, 3]].mean()
        scale = max(bbox[2] - bbox[0], bbox[3] - bbox[1]) / 200 * s_factor
        return np.array([[cx, cy, scale]])
        
    def compute_bboxes_from_keypoints(self, s_factor=1.2, hands=False):
        X = self.tracking_results['keypoints'].copy()
        mask = X[..., -1] > VIS_THRESH

        bbox = np.zeros((len(X), 3))
        bboxes_left = []
        is_right_left = []
        bboxes_right = []
        is_right_right = []
        for i, (kp, m) in enumerate(zip(X, mask)):
            bb = [kp[m, 0].min(), kp[m, 1].min(),
                  kp[m, 0].max(), kp[m, 1].max()]
            cx, cy = [(bb[2]+bb[0])/2, (bb[3]+bb[1])/2]
            bb_w = bb[2] - bb[0]
            bb_h = bb[3] - bb[1]
            s = np.stack((bb_w, bb_h)).max()
            bb = np.array((cx, cy, s))
            bbox[i] = bb

            if hands:
                # for hands
                left_hand_keyp = kp[-42:-21]
                left_valid = m[-42:-21]
                right_hand_keyp = kp[-21:]
                right_valid = m[-21:]
                
                keyp = left_hand_keyp
                bbox_left = [keyp[:,0].min(), keyp[:,1].min(), keyp[:,0].max(), keyp[:,1].max()]
                bboxes_left.append(bbox_left)
                is_right_left.append(0)

                keyp = right_hand_keyp
                bbox_right = [keyp[:,0].min(), keyp[:,1].min(), keyp[:,0].max(), keyp[:,1].max()]
                bboxes_right.append(bbox_right)
                is_right_right.append(1)
        
        bbox[:, 2] = bbox[:, 2] * s_factor / 200.0
        self.tracking_results['bbox'] = bbox

        if hands:
            boxes_left = np.stack(bboxes_left)
            right_left = np.stack(is_right_left)
            self.tracking_results['bbox_hands_left'] = boxes_left
            self.tracking_results['right_left'] = right_left

            boxes_right = np.stack(bboxes_right)
            right_right = np.stack(is_right_right)
            self.tracking_results['bbox_hands_right'] = boxes_right
            self.tracking_results['right_right'] = right_right


    def track(self, img, fps, length):
        # bbox detection
        bboxes = self.bbox_model.predict(
            img, device=self.device, classes=0, conf=BBOX_CONF, save=False, verbose=False
        )[0].boxes.xyxy.detach().cpu().numpy()
        bboxes = [{'bbox': bbox} for bbox in bboxes]
        
        # keypoints detection
        pose_results, returned_outputs = inference_top_down_pose_model(
            self.pose_model,
            img,
            person_results=bboxes,
            format='xyxy',
            return_heatmap=False,
            outputs=None)
        
        # person identification
        pose_results, self.next_id = get_track_id(
            pose_results,
            self.pose_results_last,
            self.next_id,
            use_oks=False,
            tracking_thr=TRACKING_THR,
            use_one_euro=True,
            fps=fps)
        
        
        for pose_result in pose_results:
            mask = pose_result['keypoints'][:17, -1] > VIS_THRESH
            n_valid = (mask).sum()
            if n_valid < MINIMUM_JOINTS: 
                continue
            if (mask[15]==True or mask[16]==True) and (mask[5]==True or mask[6]==True):
                _id = pose_result['track_id']
                xyxy = pose_result['bbox']
                bbox = self.xyxy_to_cxcys(xyxy)
                
                self.tracking_results['id'].append(_id)
                self.tracking_results['frame_id'].append(self.frame_id)
                self.tracking_results['bbox'].append(bbox)
                self.tracking_results['keypoints'].append(pose_result['keypoints'])
        
        self.frame_id += 1
        self.pose_results_last = pose_results


    def track_batch(self, img_list, fps, length, batch_size=32):
        test_pipeline = Compose(self.pose_model.cfg.test_pipeline)
        # Process all images
        bar = Bar('Preprocess: Tracking', fill='#', max=math.ceil(len(img_list)/batch_size))
        for i in range(0, len(img_list), batch_size):
            batch_imgs = img_list[i:i+batch_size]
            
            # Perform batch bounding box detection
            batch_results = self.bbox_model.predict(
                batch_imgs, device=self.device, classes=0, conf=BBOX_CONF, save=False, verbose=False
            )
            batch_bboxes = []
            for result in batch_results:
                bboxes = result.boxes.xyxy.detach().cpu().numpy()
                batch_bboxes.append([{'bbox': bbox} for bbox in bboxes])
            
            
            # Perform batch pose estimation
            pose_results_batch, _ = inference_top_down_pose_model_batch(
                self.pose_model,
                batch_imgs,
                person_results_batch=batch_bboxes,
                format='xyxy',
                return_heatmap=False,
                outputs=None,
                test_pipeline=test_pipeline)
            
            # Process each frame for tracking and post-processing
            for j, pose_results in enumerate(pose_results_batch):
                # Skip if no results
                if len(pose_results) == 0:
                    self.frame_id += 1
                    continue
                    
                # Person ID tracking
                pose_results, self.next_id = get_track_id(
                    pose_results,
                    self.pose_results_last,
                    self.next_id,
                    use_oks=False,
                    tracking_thr=TRACKING_THR,
                    use_one_euro=True,
                    fps=fps)

                # Post-processing
                for pose_result in pose_results:
                    mask = pose_result['keypoints'][:17, -1] > VIS_THRESH
                    n_valid = (mask).sum()
                    if n_valid < MINIMUM_JOINTS: 
                        continue
                    if (mask[15]==True or mask[16]==True) and (mask[5]==True or mask[6]==True):
                        _id = pose_result['track_id']
                        xyxy = pose_result['bbox']
                        bbox = self.xyxy_to_cxcys(xyxy)
                        
                        self.tracking_results['id'].append(_id)
                        self.tracking_results['frame_id'].append(self.frame_id)
                        self.tracking_results['bbox'].append(bbox)
                        self.tracking_results['keypoints'].append(pose_result['keypoints'])
                
                self.frame_id += 1
                self.pose_results_last = pose_results
            bar.next()
            
        return self.tracking_results


    def process(self, fps, hands=False):
        for key in ['id', 'frame_id', 'keypoints']:
            self.tracking_results[key] = np.array(self.tracking_results[key])
        self.compute_bboxes_from_keypoints(hands=hands)
            
        output = defaultdict(lambda: defaultdict(list))
        ids = np.unique(self.tracking_results['id'])
        for _id in ids:
            idxs = np.where(self.tracking_results['id'] == _id)[0]
            for key, val in self.tracking_results.items():
                if key == 'id': continue
                output[_id][key] = val[idxs]
        
        # Smooth bounding box detection
        ids = list(output.keys())
        for _id in ids:
            if len(output[_id]['bbox']) / fps < MINIMUM_FRMAES / 30:
                del output[_id]
                continue
            
            kernel = int(int(fps/2) / 2) * 2 + 1
            smoothed_bbox = np.array([signal.medfilt(param, kernel) for param in output[_id]['bbox'].T]).T
            output[_id]['bbox'] = smoothed_bbox
        
        return output