import os
import torch
import numpy as np
import smplx
from utils.joints2smpl.src.prior import MaxMixturePrior
from pytorch3d.transforms import matrix_to_axis_angle, rotation_6d_to_matrix
import torch.nn.functional as F
import pytorch3d.transforms as transforms 
import time

def compute_jitter(x):
    return torch.linalg.norm(x[:, 2:] + x[:, :-2] - 2 * x[:, 1:-1], dim=-1)

class BodyHandOptimization:
    def __init__(self, model_path='_DATA/data/SMPL_NEUTRAL.pkl',
                 prior_folder="./utils/joints2smpl/smpl_models/",
                 num_iterations=5, lr=5e-2, num_steps=10):
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.smpl_model = smplx.create(model_path, 
                                        model_type='smpl', gender='neutral', use_face_contour=True,
                                        num_expression_coeffs=10, device=self.device, use_pca=False, flat_hand_mean=True)
        self.smpl_model.eval().to(self.device)

        self.pose_prior = MaxMixturePrior(prior_folder=prior_folder,
                                          num_gaussians=8,
                                          dtype=torch.float32).eval().to(self.device)

        self.num_iterations = num_iterations
        self.lr = lr
        self.num_steps = num_steps

    def to_params(self, param):
        return torch.from_numpy(param).float().to(self.device)

    def fit_smpl_multi_frame(self, results):
        print("=== Running optimization on arms ===")
        start_time = time.time()

        batch_size = results['pose'].shape[0]
        poses = self.to_params(results['pose']).clone()  # (N, 72) - use clone() to avoid modifying original data
        betas = self.to_params(results['betas'])  # (N, 10)
        transl = torch.zeros((batch_size, 3), device=self.device)

        # Obtain target joint positions from the original pose parameters
        with torch.no_grad():
            output = self.smpl_model(
                body_pose=poses[:, 3:72].reshape(batch_size, -1),
                global_orient=poses[:, :3],
                betas=betas,
                transl=transl
            )
            target_joints = output.joints.detach()

        # === 1. Define the 6 joints to be optimized: left/right shoulder, elbow, wrist ===
        pose_start_idx = 3  # body_pose starts at index 3 in the full pose vector
        joint_ids = [16, 18, 20, 17, 19, 21]  # left/right: shoulder, elbow, wrist
        pose_indices = [pose_start_idx + j * 3 for j in joint_ids]  # indices of the corresponding joints in the pose vector

        # === 2. Extract axis-angle rotations for these joints and convert to rot6d ===
        target_axis = torch.stack([poses[:, idx:idx+3] for idx in pose_indices], dim=1)  # (N, 6, 3)
        rotmat = transforms.axis_angle_to_matrix(target_axis.reshape(-1, 3))  # (N*6, 3, 3)
        rot6d = transforms.matrix_to_rotation_6d(rotmat).reshape(batch_size, 6, 6).clone().detach().requires_grad_(True)

        optimizer = torch.optim.LBFGS([rot6d], lr=self.lr * batch_size,
                                    max_iter=self.num_iterations, line_search_fn='strong_wolfe')

        # Save the best result during optimization
        best_loss = float('inf')
        best_poses = poses.clone()

        def closure():
            optimizer.zero_grad()

            # === 3. Convert rot6d → rotmat → axis-angle ===
            rotmats = rotation_6d_to_matrix(rot6d.reshape(-1, 6))  # (N*6, 3, 3)
            axis_angle = matrix_to_axis_angle(rotmats).reshape(batch_size, 6, 3)

            # === 4. Update the corresponding joints in body_pose ===
            # Create a new poses tensor instead of modifying in-place
            current_poses = poses.clone()
            for i, idx in enumerate(pose_indices):
                current_poses[:, idx:idx+3] = axis_angle[:, i]

            body_pose = current_poses[:, 3:72].reshape(batch_size, 23, 3)

            # === 5. Run SMPL with updated pose parameters ===
            smpl_output = self.smpl_model(
                body_pose=body_pose.reshape(batch_size, -1),
                global_orient=current_poses[:, :3],
                betas=betas,
                transl=transl
            )
            joints = smpl_output.joints

            # === 6. Compute loss ===
            ARM_JOINT_IDS = [16, 17, 18, 19, 20, 21]  # arm joints: shoulder, elbow, wrist (left + right)
            position_loss = F.l1_loss(100 * joints[:, ARM_JOINT_IDS], 100 * target_joints[:, ARM_JOINT_IDS])
            # position_loss = F.l1_loss(1000 * joints, 1000 * target_joints)

            # Compute temporal smoothness (jitter) loss, only when sequence is long enough
            jitter_loss = compute_jitter(rot6d.unsqueeze(0)).mean() if batch_size > 2 else torch.tensor(0.0, device=self.device)

            jitter_loss_pos = compute_jitter(100 * joints[:, ARM_JOINT_IDS].unsqueeze(0)).mean() if batch_size > 2 else torch.tensor(0.0, device=self.device)

            # Compute pose prior loss, with masking for high-prior regions
            prior_loss = self.pose_prior(current_poses[:, 3:72], betas)
            prior_loss_mask = prior_loss > 500
            prior_loss = (prior_loss_mask * prior_loss).sum() / (prior_loss_mask.sum() + 1e-10)

            # Total loss
            total_loss = prior_loss + 100*position_loss + 200 * jitter_loss + 40 * jitter_loss_pos

            # Print individual losses
            # print(f"[Loss] Prior: {prior_loss.item():.4f}, Pos: {position_loss.item():.4f}, Jitter: {jitter_loss.item():.4f}, JitterPos: {jitter_loss_pos.item():.4f}, Total: {total_loss.item():.4f}")

            # Save best result
            nonlocal best_loss, best_poses
            if total_loss.item() < best_loss:
                best_loss = total_loss.item()
                best_poses = current_poses.clone().detach()

            # Backward pass
            total_loss.backward(retain_graph=True)
            return total_loss

        # === 7. Run the optimizer ===
        for _ in range(self.num_steps):
            optimizer.step(closure)

        end_time = time.time()
        print(f"Optimization completed in {end_time - start_time:.2f} seconds.")
        # === 8. Return the best pose result (not the final iteration) ===
        return best_poses.detach().cpu().numpy(), betas.detach().cpu().numpy()


if __name__ == "__main__":
    import joblib
    input_path = 'output/demo/K1P_JrZVYG4.3_part_002/wham_output.pkl'
    # input_path = 'output/2ciEwUy0SV4.52_part_001/wham_output.pkl'
    input = joblib.load(input_path)
    optimization = BodyHandOptimization()
    for key in input.keys():
        optimization.fit_smpl_multi_frame(input[key])
    