from __future__ import annotations

import os
import os.path as osp
from collections import defaultdict

import cv2
import torch
import numpy as np
import scipy.signal as signal
from progress.bar import Bar
from scipy.ndimage.filters import gaussian_filter1d

from configs import constants as _C
from .backbone.hmr2 import hmr2
from .backbone.utils import process_image
from ...utils.imutils import flip_kp, flip_bbox



ROOT_DIR = osp.abspath(f"{__file__}/../../../../")

class FeatureExtractor(object):
    def __init__(self, device, flip_eval=False, max_batch_size=64, hands_extractor=None):
        
        self.device = device
        self.flip_eval = flip_eval
        self.max_batch_size = max_batch_size
        
        ckpt = osp.join(ROOT_DIR, 'checkpoints', 'hmr2a.ckpt')
        self.model = hmr2(ckpt).to(device).eval()

        self.hands_extractor = hands_extractor
    
    def run(self, video, tracking_results, patch_h=256, patch_w=256):
        
        if osp.isfile(video):
            cap = cv2.VideoCapture(video)
            is_video = True
            length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width, height = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        else:   # Image list
            cap = video
            is_video = False
            length = len(video)
            height, width = cv2.imread(video[0]).shape[:2]
        
        frame_id = 0
        bar = Bar('Feature extraction ...', fill='#', max=length)
        while True:
            if is_video:
                flag, img = cap.read()
                if not flag:
                    break
            else:
                if frame_id >= len(cap):
                    break
                img = cv2.imread(cap[frame_id])
            
            for _id, val in tracking_results.items():
                if not frame_id in val['frame_id']: continue

                frame_id2 = np.where(val['frame_id'] == frame_id)[0][0]
                bbox = val['bbox'][frame_id2]
                cx, cy, scale = bbox
                
                norm_img, crop_img = process_image(img[..., ::-1].copy(), [cx, cy], scale, patch_h, patch_w)
                norm_img = torch.from_numpy(norm_img).unsqueeze(0).to(self.device)
                feature = self.model(norm_img, encode=True)
                tracking_results[_id]['features'].append(feature.cpu())
                

                if frame_id2 == 0: # First frame of this subject
                    tracking_results = self.predict_init(norm_img, tracking_results, _id, flip_eval=False)
                    
                if self.flip_eval:
                    flipped_bbox = flip_bbox(bbox, width, height)
                    tracking_results[_id]['flipped_bbox'].append(flipped_bbox)
                    
                    keypoints = val['keypoints'][frame_id2]
                    flipped_keypoints = flip_kp(keypoints, width)
                    tracking_results[_id]['flipped_keypoints'].append(flipped_keypoints)
                    
                    flipped_features = self.model(torch.flip(norm_img, (3, )), encode=True)
                    tracking_results[_id]['flipped_features'].append(flipped_features.cpu())
                    
                    if frame_id2 == 0:
                        tracking_results = self.predict_init(torch.flip(norm_img, (3, )), tracking_results, _id, flip_eval=True)

                if self.hands_extractor is not None:
                    left_hand_features = self.hands_extractor.process(tracking_results[_id]['bbox_hands_left'][frame_id2], 
                                                                                       img, tracking_results[_id]['right_left'][frame_id2])
                    right_hand_features = self.hands_extractor.process(tracking_results[_id]['bbox_hands_right'][frame_id2], 
                                                                                       img, tracking_results[_id]['right_right'][frame_id2])
                    tracking_results[_id]['left_hand_features'].append(torch.from_numpy(left_hand_features).unsqueeze(0).to(self.device))
                    tracking_results[_id]['right_hand_features'].append(torch.from_numpy(right_hand_features).unsqueeze(0).to(self.device))

            bar.next()
            frame_id += 1
        cap.release()
        cv2.destroyAllWindows()
        return self.process(tracking_results)
    
        
    def run_batch(self, video, tracking_results, patch_h=256, patch_w=256, batch_size=32):
        # 1. Load all frames
        frames = []
        if osp.isfile(video):
            cap = cv2.VideoCapture(video)
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frames.append(frame)
            cap.release()
        else:
            for frame_path in video:
                frames.append(cv2.imread(frame_path))

        height, width = frames[0].shape[:2]
        bar = Bar('Feature extraction ...', fill='#', max=len(tracking_results))

        
        for _id, val in tracking_results.items():
            frame_ids = val['frame_id']
            tracking_results[_id]['features'] = []
            tracking_results[_id]['flipped_features'] = []
            if self.flip_eval:
                tracking_results[_id]['flipped_bbox'] = []
                tracking_results[_id]['flipped_keypoints'] = []

            if self.hands_extractor is not None:
                tracking_results[_id]['left_hand_features'] = []
                tracking_results[_id]['right_hand_features'] = []

            batch_data = []
            batch_meta = []

            for i, frame_id in enumerate(frame_ids):
                frame = frames[frame_id]
                cx, cy, scale = val['bbox'][i]
                norm_img, _ = process_image(frame[..., ::-1].copy(), [cx, cy], scale, patch_h, patch_w)
                norm_img = torch.from_numpy(norm_img).unsqueeze(0)
                batch_data.append(norm_img)
                batch_meta.append((i, False))  # False = not flipped

                if self.flip_eval:
                    flipped_img = torch.flip(norm_img.clone(), dims=(3,))
                    batch_data.append(flipped_img)
                    batch_meta.append((i, True))  # True = flipped

                    flipped_bbox = flip_bbox(val['bbox'][i], width, height)
                    tracking_results[_id]['flipped_bbox'].append(flipped_bbox)

                    flipped_keypoints = flip_kp(val['keypoints'][i], width)
                    tracking_results[_id]['flipped_keypoints'].append(flipped_keypoints)

                # Forward pass if batch is ready or it's the last frame
                if len(batch_data) >= batch_size or i == len(frame_ids) - 1:
                    input_tensor = torch.cat(batch_data, dim=0).to(self.device)
                    with torch.no_grad():
                        features = self.model(input_tensor, encode=True)

                    for idx, (frame_index, is_flipped) in enumerate(batch_meta):
                        feat = features[idx:idx+1].cpu()
                        if is_flipped:
                            tracking_results[_id]['flipped_features'].append(feat)
                            if frame_index == 0:
                                self.predict_init(input_tensor[idx:idx+1], tracking_results, _id, flip_eval=True)
                        else:
                            tracking_results[_id]['features'].append(feat)
                            if frame_index == 0:
                                self.predict_init(input_tensor[idx:idx+1], tracking_results, _id, flip_eval=False)

                    batch_data = []
                    batch_meta = []

                # Hand feature extraction (still per frame)
                if self.hands_extractor is not None:
                    left_hand_feat = self.hands_extractor.process(val['bbox_hands_left'][i], frame, val['right_left'][i])
                    right_hand_feat = self.hands_extractor.process(val['bbox_hands_right'][i], frame, val['right_right'][i])
                    tracking_results[_id]['left_hand_features'].append(
                        torch.from_numpy(left_hand_feat).unsqueeze(0).to(self.device))
                    tracking_results[_id]['right_hand_features'].append(
                        torch.from_numpy(right_hand_feat).unsqueeze(0).to(self.device))

            bar.next()

        cv2.destroyAllWindows()
        return self.process(tracking_results)


    def predict_init(self, norm_img, tracking_results, _id, flip_eval=False):
        prefix = 'flipped_' if flip_eval else ''
        
        pred_global_orient, pred_body_pose, pred_betas, _ = self.model(norm_img, encode=False)
        tracking_results[_id][prefix + 'init_global_orient'] = pred_global_orient.cpu()
        tracking_results[_id][prefix + 'init_body_pose'] = pred_body_pose.cpu()
        tracking_results[_id][prefix + 'init_betas'] = pred_betas.cpu()
        return tracking_results
    
    def process(self, tracking_results):
        output = defaultdict(dict)
        
        for _id, results in tracking_results.items():
            
            for key, val in results.items():
                if isinstance(val, list):
                    if isinstance(val[0], torch.Tensor):
                        val = torch.cat(val)
                    elif isinstance(val[0], np.ndarray):
                        val = np.array(val)
                output[_id][key] = val
        
        return output