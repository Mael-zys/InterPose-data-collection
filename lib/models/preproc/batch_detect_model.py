import os
import warnings

import mmcv
import numpy as np
import torch
from mmcv.parallel import collate, scatter
from mmcv.runner import load_checkpoint
from PIL import Image

from mmpose.core.post_processing import oks_nms
from mmpose.datasets.dataset_info import DatasetInfo
from mmpose.datasets.pipelines import Compose
from mmpose.models import build_posenet
from mmpose.utils.hooks import OutputHook
from mmpose.apis.inference import _box2cs, _xywh2xyxy, _xyxy2xywh
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

def _inference_batch_pose_model(model,
                               img_batch,
                               bboxes_batch,
                               dataset='TopDownCocoDataset',
                               dataset_info=None,
                               return_heatmap=False,
                               test_pipeline=None):
    """Inference multiple images with all person bounding boxes at once.

    Args:
        model (nn.Module): The loaded pose model.
        img_batch (list[str|np.ndarray]): List of image filenames or loaded images.
        bboxes_batch (list[np.ndarray]): List of bounding boxes for each image.
        dataset (str): Dataset name.
        dataset_info (DatasetInfo): A class containing all dataset info.
        return_heatmap (bool): Flag to return heatmap.

    Returns:
        tuple:
        - poses_batch (list[np.ndarray]): Predicted poses for each image.
        - heatmaps_batch (list[np.ndarray]): Output heatmaps for each image.
    """
    cfg = model.cfg
    device = next(model.parameters()).device
    if device.type == 'cpu':
        device = -1

    # build the data pipeline
    if test_pipeline is None:
        test_pipeline = Compose(cfg.test_pipeline)

    # prepare dataset info
    if dataset_info is not None:
        dataset_name = dataset_info.dataset_name
        flip_pairs = dataset_info.flip_pairs
    else:
        warnings.warn(
            'dataset is deprecated.'
            'Please set `dataset_info` in the config.'
            'Check https://github.com/open-mmlab/mmpose/pull/663 for details.',
            DeprecationWarning)
        # Use default flip pairs based on dataset
        # (Code for determining flip_pairs based on dataset name would go here)
        dataset_name = dataset

    # Collect all data from all images
    all_batch_data = []
    bbox_ids = []  # Track which image each bbox belongs to
    
    for img_idx, (img, bboxes) in enumerate(zip(img_batch, bboxes_batch)):
        if len(bboxes) == 0:
            continue
            
        for bbox_idx, bbox in enumerate(bboxes):
            assert len(bbox) in [4, 5]
            center, scale = _box2cs(cfg, bbox)

            # prepare data
            data = {
                'center': center,
                'scale': scale,
                'bbox_score': bbox[4] if len(bbox) == 5 else 1,
                'bbox_id': 0,  # will be re-assigned later
                'dataset': dataset_name,
                'joints_3d': np.zeros((cfg.data_cfg.num_joints, 3), dtype=np.float32),
                'joints_3d_visible': np.zeros((cfg.data_cfg.num_joints, 3), dtype=np.float32),
                'rotation': 0,
                'ann_info': {
                    'image_size': np.array(cfg.data_cfg['image_size']),
                    'num_joints': cfg.data_cfg['num_joints'],
                    'flip_pairs': flip_pairs
                }
            }
            
            # Handle image data
            if isinstance(img, np.ndarray):
                data['img'] = img
            else:
                data['image_file'] = img

            data = test_pipeline(data)
            all_batch_data.append(data)
            bbox_ids.append(img_idx)

    # If no valid bboxes found in any image
    if len(all_batch_data) == 0:
        return [[] for _ in range(len(img_batch))], [[] for _ in range(len(img_batch))]

    # Collate all data and process in a single batch
    batch_data = collate(all_batch_data, samples_per_gpu=len(all_batch_data))
    batch_data = scatter(batch_data, [device])[0]

    # Forward the model
    with torch.no_grad():
        result = model(
            img=batch_data['img'],
            img_metas=batch_data['img_metas'],
            return_loss=False,
            return_heatmap=return_heatmap)

    # Reorganize results by image
    poses_batch = [[] for _ in range(len(img_batch))]
    heatmaps_batch = [[] for _ in range(len(img_batch))] if return_heatmap else None
    
    for i, img_idx in enumerate(bbox_ids):
        poses_batch[img_idx].append(result['preds'][i])
        if return_heatmap:
            heatmaps_batch[img_idx].append(result['output_heatmap'][i])
    
    # Convert lists of poses to numpy arrays for each image
    for i in range(len(poses_batch)):
        if poses_batch[i]:
            poses_batch[i] = np.stack(poses_batch[i])
        else:
            poses_batch[i] = np.array([])
            
    # Same for heatmaps if needed
    if return_heatmap:
        for i in range(len(heatmaps_batch)):
            if heatmaps_batch[i]:
                heatmaps_batch[i] = np.stack(heatmaps_batch[i])
            else:
                heatmaps_batch[i] = np.array([])

    return poses_batch, heatmaps_batch if return_heatmap else [None] * len(img_batch)


def inference_top_down_pose_model_batch(model,
                                       img_batch,
                                       person_results_batch=None,
                                       bbox_thr=None,
                                       format='xywh',
                                       dataset='TopDownCocoDataset',
                                       dataset_info=None,
                                       return_heatmap=False,
                                       outputs=None,
                                       test_pipeline=None):
    """Inference multiple images with a batch of person bounding boxes.

    Args:
        model (nn.Module): The loaded pose model.
        img_batch (list[str|np.ndarray]): List of image filenames or loaded images.
        person_results_batch (list[list[dict]], optional): List of lists of detected 
            persons that contains ``bbox`` and/or ``track_id`` for each image.
        bbox_thr (float | None): Threshold for bounding boxes.
        format (str): bbox format ('xyxy' | 'xywh'). Default: 'xywh'.
        dataset (str): Dataset name, e.g. 'TopDownCocoDataset'.
        dataset_info (DatasetInfo): A class containing all dataset info.
        return_heatmap (bool): Flag to return heatmap, default: False
        outputs (list(str) | tuple(str)): Names of layers whose outputs
            need to be returned. Default: None.

    Returns:
        tuple:
        - pose_results_batch (list[list[dict]]): The bbox & pose info for each image.
        - returned_outputs_batch (list[list[dict]]): Output feature maps for each image.
    """
    # get dataset info
    if (dataset_info is None and hasattr(model, 'cfg')
            and 'dataset_info' in model.cfg):
        dataset_info = DatasetInfo(model.cfg.dataset_info)
    if dataset_info is None:
        warnings.warn(
            'dataset is deprecated.'
            'Please set `dataset_info` in the config.'
            'Check https://github.com/open-mmlab/mmpose/pull/663'
            ' for details.', DeprecationWarning)

    # only two kinds of bbox format is supported.
    assert format in ['xyxy', 'xywh']

    batch_size = len(img_batch)
    pose_results_batch = []
    returned_outputs_batch = []
    
    # Create dummy person results if not provided
    if person_results_batch is None:
        person_results_batch = []
        for i, img in enumerate(img_batch):
            if isinstance(img, str):
                width, height = Image.open(img).size
            else:
                height, width = img.shape[:2]
            person_results_batch.append([{'bbox': np.array([0, 0, width, height])}])
    
    # Process bounding boxes for all images
    bboxes_batch = []
    valid_person_results_batch = []
    valid_indices = []
    
    for i, person_results in enumerate(person_results_batch):
        if len(person_results) == 0:
            bboxes_batch.append(np.zeros((0, 5)))
            valid_person_results_batch.append([])
            valid_indices.append([])
            continue
            
        bboxes = np.array([box['bbox'] for box in person_results])
        
        # Select bboxes by score threshold
        if bbox_thr is not None and bboxes.shape[1] == 5:
            valid_idx = np.where(bboxes[:, 4] > bbox_thr)[0]
            bboxes = bboxes[valid_idx]
            valid_person_results = [person_results[j] for j in valid_idx]
            valid_indices.append(valid_idx)
        else:
            valid_person_results = person_results
            valid_indices.append(np.arange(len(person_results)))
        
        # Convert bbox format if needed
        if format == 'xyxy':
            bboxes_xywh = _xyxy2xywh(bboxes)
        else:
            bboxes_xywh = bboxes
            
        bboxes_batch.append(bboxes_xywh)
        valid_person_results_batch.append(valid_person_results)
    
    # Use OutputHook to capture intermediate outputs if needed
    with OutputHook(model, outputs=outputs, as_tensor=False) as h:
        # Perform batch inference on all images and bboxes
        poses_batch, heatmaps_batch = _inference_batch_pose_model(
            model,
            img_batch,
            bboxes_batch,
            dataset=dataset,
            dataset_info=dataset_info,
            return_heatmap=return_heatmap,
            test_pipeline=test_pipeline)
        
        if return_heatmap:
            h.layer_outputs['heatmap'] = heatmaps_batch
        
        returned_outputs = [h.layer_outputs] * batch_size  # Same outputs for all images in batch
    
    # Construct the final results
    for i in range(batch_size):
        pose_results = []
        
        # Skip if no valid bboxes for this image
        if len(valid_person_results_batch[i]) == 0:
            pose_results_batch.append([])
            returned_outputs_batch.append([])
            continue
        
        # Convert bbox format back for output
        if format == 'xyxy':
            bboxes_xyxy = np.array([box['bbox'] for box in valid_person_results_batch[i]])
        else:
            bboxes_xywh = np.array([box['bbox'] for box in valid_person_results_batch[i]])
            bboxes_xyxy = _xywh2xyxy(bboxes_xywh)
        
        # Combine pose results with original person data
        for pose_idx, (pose, person_result, bbox_xyxy) in enumerate(zip(
                poses_batch[i], valid_person_results_batch[i], bboxes_xyxy)):
            pose_result = person_result.copy()
            pose_result['keypoints'] = pose
            pose_result['bbox'] = bbox_xyxy
            pose_results.append(pose_result)
        
        pose_results_batch.append(pose_results)
        returned_outputs_batch.append(returned_outputs[i])
    
    return pose_results_batch, returned_outputs_batch