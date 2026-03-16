import os
import os.path as osp

import cv2
import torch
import imageio
import numpy as np
from progress.bar import Bar

from lib.vis.renderer import Renderer, get_global_cameras
from textwrap import wrap

def add_title(img_glob, results, frame_i, sid, title_text=None,
              font_color=(255, 255, 255), use_background=True,
              max_text_height_ratio=0.1):
    """
    Add title text to the top of an image with auto-wrapping, adaptive font size,
    and a height limit (default 10% of image height).
    
    Parameters:
    - img_glob: Input image (OpenCV format)
    - results: Dictionary containing text information
    - frame_i: Current frame number
    - sid: Current sample ID
    - title_text: Additional title text
    - font_color: Font color (BGR)
    - use_background: Whether to draw a semi-transparent background
    - max_text_height_ratio: Maximum text area as a ratio of image height (default 0.1)
    """
    # Get text content
    text_data = results.get(sid, {}).get("text", None)
    if title_text is None:
        title_text = ""

    if text_data:
        title_text = f'Frame id: {frame_i}, {title_text}, Text: {text_data}'
    elif title_text:
        title_text = f'Frame id: {frame_i}, {title_text}'
    else:
        title_text = f'Frame id: {frame_i}'

    # Font settings
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_thickness = 1
    image_h, image_w = img_glob.shape[:2]
    max_text_height = int(image_h * max_text_height_ratio)  # Adjustable maximum text height
    max_width = image_w - 10  # Margin of 10px

    # Font scale range
    min_scale = 0.3
    max_scale = 1.0
    step = 0.02

    # Try font sizes from largest to smallest to find suitable size
    font_scale = max_scale
    optimal_lines = []
    optimal_scale = min_scale

    while font_scale >= min_scale:
        # Estimate how many characters fit on one line (based on font width)
        avg_char_width = cv2.getTextSize("x", font, font_scale, font_thickness)[0][0]
        if avg_char_width == 0:
            break  # Prevent division by zero
        wrap_width = max(10, int(max_width // avg_char_width))

        # Auto line wrapping
        lines = []
        for para in title_text.split('\n'):
            lines.extend(wrap(para, wrap_width))

        # Calculate total height
        line_height = int(cv2.getTextSize("A", font, font_scale, font_thickness)[0][1] * 1.5)
        total_height = len(lines) * line_height

        if total_height <= max_text_height:
            optimal_lines = lines
            optimal_scale = font_scale
            break  # Stop when suitable font size is found

        font_scale -= step

    # If no suitable font size is found, use minimum scale
    if not optimal_lines:
        avg_char_width = cv2.getTextSize("x", font, min_scale, font_thickness)[0][0]
        wrap_width = max(10, int(max_width // avg_char_width))
        optimal_lines = []
        for para in title_text.split('\n'):
            optimal_lines.extend(wrap(para, wrap_width))
        optimal_scale = min_scale
        line_height = int(cv2.getTextSize("A", font, optimal_scale, font_thickness)[0][1] * 1.5)
    else:
        line_height = int(cv2.getTextSize("A", font, optimal_scale, font_thickness)[0][1] * 1.5)

    # === Adjust text top position ===
    ascent = cv2.getTextSize("A", font, optimal_scale, font_thickness)[0][1]
    line_height = int(ascent * 1.5)
    total_text_height = len(optimal_lines) * line_height

    # Background area starts from top, not exceeding maximum height
    background_top = 0
    background_bottom = min(max_text_height, total_text_height + 10)

    # First line baseline position (vertically centered in background)
    first_line_y = background_top + ((background_bottom - background_top - total_text_height) // 2) + ascent

    # === Draw background ===
    if use_background:
        overlay = img_glob.copy()
        cv2.rectangle(
            overlay,
            (0, background_top),
            (image_w, background_bottom),
            (0, 0, 0), thickness=-1
        )
        alpha = 0.4
        img_glob[:] = cv2.addWeighted(overlay, alpha, img_glob, 1 - alpha, 0)

    # === Draw text ===
    for i, line in enumerate(optimal_lines):
        text_size = cv2.getTextSize(line, font, optimal_scale, font_thickness)[0]
        text_x = (image_w - text_size[0]) // 2
        line_y = first_line_y + i * line_height

        # Outline color
        outline_color = (0, 0, 0) if font_color != (0, 0, 0) else (255, 255, 255)

        # Draw outline
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue
                cv2.putText(img_glob, line, (text_x + dx, line_y + dy), font,
                            optimal_scale, outline_color, font_thickness + 1, cv2.LINE_AA)

        # Draw main text
        cv2.putText(img_glob, line, (text_x, line_y), font,
                    optimal_scale, font_color, font_thickness, cv2.LINE_AA)
        
def run_vis_on_demo(cfg, video, results, output_pth, smpl, vis_global=True, smplx_model=None, out_video_name='output.mp4', 
                    title_text=None, visualize_hamer=False, hand_faces=None):
    # to torch tensor
    tt = lambda x: torch.from_numpy(x).float().to(cfg.DEVICE)
    
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width, height = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    
    # create renderer with cliff focal length estimation
    focal_length = (width ** 2 + height ** 2) ** 0.5
    if smplx_model is not None:
        renderer = Renderer(width, height, focal_length, cfg.DEVICE, smplx_model.faces)
        if visualize_hamer:
            idx_0 = list(results.keys())[0]
            renderer_left = Renderer(width, height, results[idx_0]['hand_scaled_focal_length'], cfg.DEVICE, hand_faces[:,[0,2,1]])
            renderer_right = Renderer(width, height, results[idx_0]['hand_scaled_focal_length'], cfg.DEVICE, hand_faces)
    else:
        renderer = Renderer(width, height, focal_length, cfg.DEVICE, smpl.faces)
    
    if vis_global:
        # setup global coordinate subject
        # current implementation only visualize the subject appeared longest
        n_frames = {k: len(results[k]['frame_ids']) for k in results.keys()}
        sid = max(n_frames, key=n_frames.get)
        if smplx_model is not None:
            batch_size = results[sid]['pose_world'].shape[0]
            global_output = smplx_model(
                body_pose=tt(results[sid]['pose_world'][:, 3:66].reshape(batch_size, 21, 3)), 
                global_orient=tt(results[sid]['pose_world'][:, :3].reshape(batch_size, 3)),
                betas=tt(results[sid]['betas'].reshape(batch_size, 10)),
                transl=tt(results[sid]['trans_world'].reshape(batch_size, 3)),

                left_hand_pose=tt(results[sid]['left_hand_pose'].reshape(batch_size, 15, 3)),
                right_hand_pose=tt(results[sid]['right_hand_pose'].reshape(batch_size, 15, 3)),

                expression=tt(np.zeros((batch_size, 10))),
                jaw_pose=tt(np.zeros((batch_size, 3))),
                leye_pose=tt(np.zeros((batch_size, 3))),
                reye_pose=tt(np.zeros((batch_size, 3))),
            )
        else:
            global_output = smpl.get_output(
                body_pose=tt(results[sid]['pose_world'][:, 3:]), 
                global_orient=tt(results[sid]['pose_world'][:, :3]),
                betas=tt(results[sid]['betas']),
                transl=tt(results[sid]['trans_world']))
        
        verts_glob = global_output.vertices.cpu()
        verts_glob[..., 1] = verts_glob[..., 1] - verts_glob[..., 1].min()
        cx, cz = (verts_glob.mean(1).max(0)[0] + verts_glob.mean(1).min(0)[0])[[0, 2]] / 2.0
        sx, sz = (verts_glob.mean(1).max(0)[0] - verts_glob.mean(1).min(0)[0])[[0, 2]]
        scale = max(sx.item(), sz.item()) * 1.5
        
        # set default ground
        renderer.set_ground(scale, cx.item(), cz.item())
        
        # build global camera
        global_R, global_T, global_lights = get_global_cameras(verts_glob, cfg.DEVICE)
    
    # build default camera
    default_R, default_T = torch.eye(3), torch.zeros(3)
    
    writer = imageio.get_writer(
        osp.join(output_pth, out_video_name), 
        fps=fps, mode='I', format='FFMPEG', macro_block_size=1
    )
    bar = Bar('Rendering results ...', fill='#', max=length)
    
    frame_i = 0
    _global_R, _global_T = None, None
    # run rendering
    while (cap.isOpened()):
        flag, org_img = cap.read()
        if not flag: break
        img = org_img[..., ::-1].copy()
        
        # render onto the input video
        renderer.create_camera(default_R, default_T)
        for _id, val in results.items():
            # render onto the image
            frame_i2 = np.where(val['frame_ids'] == frame_i)[0]
            if len(frame_i2) == 0: continue
            frame_i2 = frame_i2[0]
            if smplx_model is not None:
                if visualize_hamer:
                    # default_T_hand = torch.zeros(3)
                    # default_T_hand[0] = width / 2.0
                    # default_T_hand[1] = height / 2.0
                    # default_T_hand[2] = 1
                    renderer_left.create_camera(default_R, default_T)
                    renderer_right.create_camera(default_R, default_T)
                    img = renderer_left.render_mesh(torch.from_numpy(val['left_verts'][frame_i2]).to(cfg.DEVICE), img)
                    img = renderer_right.render_mesh(torch.from_numpy(val['right_verts'][frame_i2]).to(cfg.DEVICE), img)
                else:
                    img = renderer.render_mesh(torch.from_numpy(val['verts_smplx'][frame_i2]).to(cfg.DEVICE), img)
                
            else:
                img = renderer.render_mesh(torch.from_numpy(val['verts'][frame_i2]).to(cfg.DEVICE), img)
        
        if vis_global:
            # render the global coordinate
            if frame_i in results[sid]['frame_ids']:
                frame_i3 = np.where(results[sid]['frame_ids'] == frame_i)[0]
                verts = verts_glob[[frame_i3]].to(cfg.DEVICE)
                faces = renderer.faces.clone().squeeze(0)
                colors = torch.ones((1, 4)).float().to(cfg.DEVICE); colors[..., :3] *= 0.9
                
                # global_T[:,1] = -0.1
                # global_R[:,1, 0] = 0
                # global_R[:,1, 1] = 1
                # global_R[:,1, 2] = 0
                # global_R[:,2, 0] = 1
                # global_R[:,2, 1] = 0
                # global_R[:,2, 2] = 0
                
                if _global_R is None:
                    _global_R = global_R[frame_i3].clone(); _global_T = global_T[frame_i3].clone()
                cameras = renderer.create_camera(global_R[frame_i3], global_T[frame_i3])
                img_glob = renderer.render_with_ground(verts, faces, colors, cameras, global_lights)

            else:
                bar.next()
                frame_i += 1
                continue
            try: img = np.concatenate((img, img_glob), axis=1)
            except: img = np.concatenate((img, np.ones_like(img) * 255), axis=1)
        
        if title_text:
            add_title(img, results, frame_i, sid, title_text)

        writer.append_data(img)
        bar.next()
        frame_i += 1
    writer.close()
    cap.release()
    cv2.destroyAllWindows()


def run_vis_video_overlay_gt_pred(device, video, results, output_pth, smpl=None, vis_global=True, smplx_model=None, out_video_name='output.mp4', 
                    title_text=None, sid=None, mode=0, prediction=None):
    # mode: 0 means get the original video with the selected frames
    # mode: 1 means overlay the smplx body the video
    # mode: 2 means only generate the global motion to the video
    # mode: 3 means only generate smplx body motion video

    # to torch tensor
    tt = lambda x: torch.from_numpy(x).float().to(device)
    
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width, height = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    
    # create renderer with cliff focal length estimation
    focal_length = (width ** 2 + height ** 2) ** 0.5
    if smplx_model is not None:
        renderer = Renderer(width, height, focal_length, device, smplx_model.faces)
    else:
        renderer = Renderer(width, height, focal_length, device, smpl.faces)
    
    if sid is None:
        n_frames = {k: len(results[k]['frame_ids']) for k in results.keys()}
        sid = max(n_frames, key=n_frames.get)

    if smplx_model is not None:
        batch_size = results[sid]['pose'].shape[0]
            
        global_output = smplx_model(
            body_pose=tt(results[sid]['pose'][:, 3:66].reshape(batch_size, 21, 3)), 
            global_orient=tt(results[sid]['pose'][:, :3].reshape(batch_size, 3)),
            betas=tt(results[sid]['betas'].reshape(batch_size, 10)),
            transl=tt(results[sid]['trans'].reshape(batch_size, 3)),

            left_hand_pose=tt(results[sid]['left_hand_pose'].reshape(batch_size, 15, 3)),
            right_hand_pose=tt(results[sid]['right_hand_pose'].reshape(batch_size, 15, 3)),

            expression=tt(np.zeros((batch_size, 10))),
            jaw_pose=tt(np.zeros((batch_size, 3))),
            leye_pose=tt(np.zeros((batch_size, 3))),
            reye_pose=tt(np.zeros((batch_size, 3))),
        )
        # calculate smplx offsets
        joints = global_output.joints.cpu().numpy()
        offset = joints[..., 0, :] - results[sid]['trans'].reshape(batch_size, 3)
        results[sid]['verts_smplx'] = global_output.vertices.cpu().numpy() - offset[:, None, :]

    if vis_global:
        # setup global coordinate subject
        # current implementation only visualize the subject appeared longest
        if smplx_model is not None:
            batch_size = results[sid]['pose_world'].shape[0]
            global_output = smplx_model(
                body_pose=tt(results[sid]['pose_world'][:, 3:66].reshape(batch_size, 21, 3)), 
                global_orient=tt(results[sid]['pose_world'][:, :3].reshape(batch_size, 3)),
                betas=tt(results[sid]['betas'].reshape(batch_size, 10)),
                transl=tt(results[sid]['trans_world'].reshape(batch_size, 3)),

                left_hand_pose=tt(results[sid]['left_hand_pose'].reshape(batch_size, 15, 3)),
                right_hand_pose=tt(results[sid]['right_hand_pose'].reshape(batch_size, 15, 3)),

                expression=tt(np.zeros((batch_size, 10))),
                jaw_pose=tt(np.zeros((batch_size, 3))),
                leye_pose=tt(np.zeros((batch_size, 3))),
                reye_pose=tt(np.zeros((batch_size, 3))),
            )

            if prediction is not None:
                batch_size = min(prediction['pose'].shape[1], results[sid]['pose_world'].shape[0])
                global_output_pred = smplx_model(
                    body_pose=tt(prediction['pose'][0, :batch_size, 3:66].reshape(batch_size, 21, 3)), 
                    global_orient=tt(prediction['pose'][0, :batch_size, :3].reshape(batch_size, 3)),
                    betas=tt(results[sid]['betas'].reshape(-1, 10)[:batch_size]),
                    transl=tt(prediction['trans'][0,:batch_size].reshape(batch_size, 3)),

                    left_hand_pose=tt(np.zeros((batch_size, 15, 3))),
                    right_hand_pose=tt(np.zeros((batch_size, 15, 3))),

                    expression=tt(np.zeros((batch_size, 10))),
                    jaw_pose=tt(np.zeros((batch_size, 3))),
                    leye_pose=tt(np.zeros((batch_size, 3))),
                    reye_pose=tt(np.zeros((batch_size, 3))),
                )
                verts_glob_pred = global_output_pred.vertices.cpu()
                verts_glob_pred[..., 1] = verts_glob_pred[..., 1] - verts_glob_pred[..., 1].min()
        else:
            global_output = smpl.get_output(
                body_pose=tt(results[sid]['pose_world'][:, 3:]), 
                global_orient=tt(results[sid]['pose_world'][:, :3]),
                betas=tt(results[sid]['betas']),
                transl=tt(results[sid]['trans_world']))
            
            if prediction is not None:
                # TODO
                verts_glob_pred = None

        verts_glob = global_output.vertices.cpu()
        verts_glob[..., 1] = verts_glob[..., 1] - verts_glob[..., 1].min()
        cx, cz = (verts_glob.mean(1).max(0)[0] + verts_glob.mean(1).min(0)[0])[[0, 2]] / 2.0
        sx, sz = (verts_glob.mean(1).max(0)[0] - verts_glob.mean(1).min(0)[0])[[0, 2]]
        scale = max(sx.item(), sz.item()) * 1.5
        
        # set default ground
        renderer.set_ground(scale, cx.item(), cz.item())
        
        # build global camera
        global_R, global_T, global_lights = get_global_cameras(verts_glob, device)

    # build default camera
    default_R, default_T = torch.eye(3), torch.zeros(3)
    
    frame_i = 0
    _global_R, _global_T = None, None
    # --- 预处理：模式列表与输出路径 ---
    if not isinstance(mode, (list, tuple)):
        mode = [mode]

    frame_ids = results[sid]['frame_ids']
    frame_set = set(frame_ids)
    frame_map = {fid: idx for idx, fid in enumerate(frame_ids)}  # 映射到结果索引

    for m in mode:
        # 创建 writer 和进度条
        output_name = out_video_name.replace('.mp4', f'_mode{m}.mp4')
        if os.path.exists(osp.join(output_pth, output_name)):
            continue
        writer = imageio.get_writer(
            osp.join(output_pth, output_name), 
            fps=fps, mode='I', format='FFMPEG', macro_block_size=1
        )
        bar = Bar(f'Rendering mode {m} ...', fill='#', max=len(frame_ids))

        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # 重置视频读取位置
        frame_i = 0
        _global_R, _global_T = None, None
        read_id = 0

        while cap.isOpened():
            flag, org_img = cap.read()
            if not flag:
                break

            if frame_i not in frame_set:
                frame_i += 1
                continue  # 跳过无关帧

            img = org_img[..., ::-1].copy()
            frame_idx = frame_map[frame_i]

            if m == 0:
                # 不渲染，保留原帧
                pass

            elif m == 1:
                # 渲染 SMPL/SMPLX 到原图
                renderer.create_camera(default_R, default_T)
                if smplx_model is not None:
                    img = renderer.render_mesh(torch.from_numpy(results[sid]['verts_smplx'][frame_idx]).to(device), img)
                else:
                    img = renderer.render_mesh(torch.from_numpy(results[sid]['verts'][frame_idx]).to(device), img)

            elif m == 2 and vis_global:
                # 纯 global 人体渲染
                img = np.ones_like(img) * 255
                verts = verts_glob[[frame_idx]].to(device)
                faces = renderer.faces.clone().squeeze(0)
                colors = torch.ones((1, 4)).float().to(device)
                colors[..., :3] *= 0.9

                # global_T[:,1] = -0.1
                # global_R[:,1, 0] = 0
                # global_R[:,1, 1] = 1
                # global_R[:,1, 2] = 0
                # global_R[:,2, 0] = 1
                # global_R[:,2, 1] = 0
                # global_R[:,2, 2] = 0

                if _global_R is None:
                    _global_R = global_R[frame_idx].clone()
                    _global_T = global_T[frame_idx].clone()

                cameras = renderer.create_camera(global_R[frame_idx], global_T[frame_idx])
                img = renderer.render_with_ground(verts, faces, colors, cameras, global_lights)

            elif m == 3:
                # 渲染 SMPL/SMPLX 到原图
                img = np.ones_like(img) * 255
                renderer.create_camera(default_R, default_T)
                if smplx_model is not None:
                    img = renderer.render_mesh(torch.from_numpy(results[sid]['verts_smplx'][frame_idx]).to(device), img)
                else:
                    img = renderer.render_mesh(torch.from_numpy(results[sid]['verts'][frame_idx]).to(device), img)

            if title_text:
                add_title(img, results, frame_i, sid, title_text)

            writer.append_data(img)
            bar.next()
            frame_i += 1

        writer.close()
        bar.finish()

    # --------- 可视化 prediction 作为额外视频 ---------
    if prediction is not None and verts_glob_pred is not None:
        pred_out_name = out_video_name.replace('.mp4', '_prediction.mp4')
        if os.path.exists(osp.join(output_pth, pred_out_name)):
            return
        writer = imageio.get_writer(
            osp.join(output_pth, pred_out_name),
            fps=fps, mode='I', format='FFMPEG', macro_block_size=1
        )
        bar = Bar('Rendering prediction ...', fill='#', max=len(frame_ids))

        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        frame_i = 0
        _global_R, _global_T = None, None

        for _ in range(length):
            flag, org_img = cap.read()
            if not flag:
                break
            if frame_i not in frame_set:
                frame_i += 1
                continue

            img = np.ones_like(org_img[..., ::-1]) * 255
            frame_idx = frame_map[frame_i]

            verts_pred = verts_glob_pred[frame_idx:frame_idx+1].to(device)
            faces = renderer.faces.clone().squeeze(0)
            colors = torch.ones((1, 4)).float().to(device)
            colors[..., :3] *= 0.9

            # 使用 mode 2 同样的 global 相机视角
            if _global_R is None:
                _global_R = global_R[frame_idx].clone()
                _global_T = global_T[frame_idx].clone()

            cameras = renderer.create_camera(global_R[frame_idx], global_T[frame_idx])
            img = renderer.render_with_ground(verts_pred, faces, colors, cameras, global_lights)

            writer.append_data(img)
            bar.next()
            frame_i += 1

        writer.close()
        bar.finish()

    cap.release()
    cv2.destroyAllWindows()