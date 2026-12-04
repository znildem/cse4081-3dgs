#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import numpy as np
from utils.general_utils import inverse_sigmoid, build_rotation
from optimization.adam import NevaAdam
from optimization.lr_schedule import exponential_lr
from optimization.activations import scaling_activation, opacity_activation, rotation_activation
from torch import nn
import os
import json
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from utils.sh_utils import RGB2SH
from simple_knn._C import distCUDA2
from utils.graphics_utils import BasicPointCloud
from utils.general_utils import strip_symmetric, build_scaling_rotation

try:
    from diff_gaussian_rasterization import SparseGaussianAdam
except:
    pass

class GaussianModel:

    def setup_functions(self): # Neva
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm

        self.scaling_activation = scaling_activation
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation

        self.opacity_activation = opacity_activation

        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = rotation_activation


    def __init__(self, sh_degree, optimizer_type="default"):
        self.active_sh_degree = 0
        self.optimizer_type = optimizer_type
        self.max_sh_degree = sh_degree  
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        self.setup_functions()

    def capture(self):
        return (
            self.active_sh_degree,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
        )
    
    def restore(self, model_args, training_args):
        (self.active_sh_degree, 
        self._xyz, 
        self._features_dc, 
        self._features_rest,
        self._scaling, 
        self._rotation, 
        self._opacity,
        self.max_radii2D, 
        xyz_gradient_accum, 
        denom,
        opt_dict, 
        self.spatial_lr_scale) = model_args
        self.training_setup(training_args)
        self.xyz_gradient_accum = xyz_gradient_accum
        self.denom = denom
        self.optimizer.load_state_dict(opt_dict)

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)
    
    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)
    
    @property
    def get_xyz(self):
        return self._xyz
    
    @property
    def get_features(self):
        features_dc = self._features_dc
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)
    
    @property
    def get_features_dc(self):
        return self._features_dc
    
    @property
    def get_features_rest(self):
        return self._features_rest
    
    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)
    
    @property
    def get_exposure(self):
        return self._exposure

    def get_exposure_from_name(self, image_name):
        if self.pretrained_exposures is None:
            return self._exposure[self.exposure_mapping[image_name]]
        else:
            return self.pretrained_exposures[image_name]
    
    def get_covariance(self, scaling_modifier = 1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self._rotation)

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    def create_from_pcd(self, pcd : BasicPointCloud, cam_infos : int, spatial_lr_scale : float):
        self.spatial_lr_scale = spatial_lr_scale
        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[:, :3, 0 ] = fused_color
        features[:, 3:, 1:] = 0.0

        print("Number of points at initialisation : ", fused_point_cloud.shape[0])

        dist2 = torch.clamp_min(distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()), 0.0000001)
        scales = torch.log(torch.sqrt(dist2))[...,None].repeat(1, 3)
        rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
        rots[:, 0] = 1

        opacities = self.inverse_opacity_activation(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        self.exposure_mapping = {cam_info.image_name: idx for idx, cam_info in enumerate(cam_infos)}
        self.pretrained_exposures = None
        exposure = torch.eye(3, 4, device="cuda")[None].repeat(len(cam_infos), 1, 1)
        self._exposure = nn.Parameter(exposure.requires_grad_(True))

    def training_setup(self, training_args): # Neva
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._features_dc], 'lr': training_args.feature_lr, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': training_args.feature_lr / 20.0, "name": "f_rest"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"}
        ]
        self.optimizer = NevaAdam(l, lr = 0.0, eps = 1e-15)
        # Position learning rate decays exponentially over training (scaled by scene size)
        self.xyz_scheduler_args = exponential_lr(lr_init = training_args.position_lr_init * self.spatial_lr_scale,
                    lr_final = training_args.position_lr_final * self.spatial_lr_scale,
                    max_steps = training_args.position_lr_max_steps,
                    delay_mult = training_args.position_lr_delay_mult)

        # Exposure compensation is an optional reference feature that our training does not use
        self.exposure_optimizer = None
        self.exposure_scheduler_args = None

    def update_learning_rate(self, iteration): # Neva
        """
        Called every training step: sets the position learning rate from the schedule.
        """
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group["lr"] = lr
                return lr

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # All channels except the 3 DC
        for i in range(self._features_dc.shape[1]*self._features_dc.shape[2]):
            l.append('f_dc_{}'.format(i))
        for i in range(self._features_rest.shape[1]*self._features_rest.shape[2]):
            l.append('f_rest_{}'.format(i))
        l.append('opacity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        return l

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    def reset_opacity(self):
        # Alfonso - density control
        # Every opacity above 0.01 is pushed down to 0.01
        capped = torch.clamp(self.get_opacity, max=0.01)
        # Back to stored form, then swap it into the optimizer
        stored = self.inverse_opacity_activation(capped)
        swapped = self.replace_tensor_to_optimizer(stored, "opacity")
        self._opacity = swapped["opacity"]

    def load_ply(self, path, use_train_test_exp = False):
        plydata = PlyData.read(path)
        if use_train_test_exp:
            exposure_file = os.path.join(os.path.dirname(path), os.pardir, os.pardir, "exposure.json")
            if os.path.exists(exposure_file):
                with open(exposure_file, "r") as f:
                    exposures = json.load(f)
                self.pretrained_exposures = {image_name: torch.FloatTensor(exposures[image_name]).requires_grad_(False).cuda() for image_name in exposures}
                print(f"Pretrained exposures loaded.")
            else:
                print(f"No exposure to be loaded at {exposure_file}")
                self.pretrained_exposures = None

        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])),  axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key = lambda x: int(x.split('_')[-1]))
        assert len(extra_f_names)==3*(self.max_sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        features_extra = features_extra.reshape((features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))

        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key = lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key = lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True))
        self._features_dc = nn.Parameter(torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(torch.tensor(features_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
        self._rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True))

        self.active_sh_degree = self.max_sh_degree

    def replace_tensor_to_optimizer(self, tensor, name): # Neva
        """
        Opacity reset: swap in new values and clear that group's Adam memory.
        """
        return self.optimizer.replace_param(name, tensor)

    def _prune_optimizer(self, mask): # Neva
        """
        Pruning: keep only the Gaussians where mask is True, in the parameter and in Adam's memory.
        """
        return self.optimizer.prune_rows(mask)

    def prune_points(self, mask):
        # Alfonso - density control
        # mask is True for the Gaussians to delete
        keep = ~mask
        kept = self._prune_optimizer(keep)

        # Save the shorter tensors the optimizer hands back
        self._xyz = kept["xyz"]
        self._features_dc = kept["f_dc"]
        self._features_rest = kept["f_rest"]
        self._opacity = kept["opacity"]
        self._scaling = kept["scaling"]
        self._rotation = kept["rotation"]

        # Same rows come out of the evidence arrays
        self.xyz_gradient_accum = self.xyz_gradient_accum[keep]
        self.denom = self.denom[keep]
        self.max_radii2D = self.max_radii2D[keep]
        self.tmp_radii = self.tmp_radii[keep]

    def cat_tensors_to_optimizer(self, tensors_dict): # Neva
        """
        Clone/split: append new Guassians, with fresh (zero) Adam memory.
        """
        return self.optimizer.add_rows(tensors_dict)

    def densification_postfix(self, new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation, new_tmp_radii):
        # Alfonso - density control
        # New Gaussians go on the end of every table
        new_rows = {"xyz": new_xyz,
                    "f_dc": new_features_dc,
                    "f_rest": new_features_rest,
                    "opacity": new_opacities,
                    "scaling": new_scaling,
                    "rotation": new_rotation}
        longer = self.cat_tensors_to_optimizer(new_rows)

        # Save the longer tensors, and add the new radii on the end too
        self._xyz = longer["xyz"]
        self._features_dc = longer["f_dc"]
        self._features_rest = longer["f_rest"]
        self._opacity = longer["opacity"]
        self._scaling = longer["scaling"]
        self._rotation = longer["rotation"]
        self.tmp_radii = torch.cat((self.tmp_radii, new_tmp_radii))

        # Evidence starts over for everyone
        total = self._xyz.shape[0]
        where = self._xyz.device
        self.xyz_gradient_accum = torch.zeros((total, 1), device=where)
        self.denom = torch.zeros((total, 1), device=where)
        self.max_radii2D = torch.zeros((total), device=where)

    def random_normal(self, shape, where):
        # Alfonso - density control
        # Normal random numbers from two uniform ones (Box-Muller)
        # u1 is in (0, 1], so the log never sees 0
        u1 = 1 - torch.rand(shape, device=where)
        u2 = torch.rand(shape, device=where)
        return torch.sqrt(-2 * torch.log(u1)) * torch.cos(2 * 3.141592653589793 * u2)

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        # Alfonso - density control
        # Big Gaussians that need help -> N smaller ones each
        # How many Gaussians there are now, and where they live (CPU or GPU)
        total = self._xyz.shape[0]
        where = self._xyz.device

        # grads only covers the Gaussians from before cloning, new clones get 0
        pull = torch.zeros((total), device=where)
        pull[:grads.shape[0]] = grads.squeeze()

        # Pick the ones pulled hard enough AND bigger than the size cutoff
        size = self.get_scaling
        needs_help = pull >= grad_threshold
        big = size.max(dim=1).values > self.percent_dense * scene_extent
        picked = needs_help & big

        # Random spot inside each parent: a longer axis lets the child land farther out
        parent_size = size[picked].repeat(N, 1)
        offset = parent_size * self.random_normal(parent_size.shape, where)
        # Turn the offset the same way the parent is turned
        turn = build_rotation(self._rotation[picked]).repeat(N, 1, 1)
        offset = (turn @ offset.unsqueeze(-1)).squeeze(-1)

        # Child position = parent center + turned offset
        new_xyz = self._xyz[picked].repeat(N, 1) + offset
        # Children are 1.6x smaller (0.8 * N with N = 2), stored as log
        new_scaling = self.scaling_inverse_activation(parent_size / (0.8 * N))
        # Everything else is copied from the parent
        new_rotation = self._rotation[picked].repeat(N, 1)
        new_features_dc = self._features_dc[picked].repeat(N, 1, 1)
        new_features_rest = self._features_rest[picked].repeat(N, 1, 1)
        new_opacity = self._opacity[picked].repeat(N, 1)
        new_tmp_radii = self.tmp_radii[picked].repeat(N)

        # Add the children on the end
        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacity, new_scaling, new_rotation, new_tmp_radii)

        # Parents go away, the children just added stay
        children = torch.zeros(N * int(picked.sum()), dtype=torch.bool, device=where)
        self.prune_points(torch.cat((picked, children)))

    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        # Alfonso - density control
        # Small Gaussians that need help -> one exact copy each
        # Length of each pull, then pick the ones pulled hard enough AND no bigger than the size cutoff
        pull = torch.sqrt((grads * grads).sum(dim=-1))
        needs_help = pull >= grad_threshold
        small = self.get_scaling.max(dim=1).values <= self.percent_dense * scene_extent
        picked = needs_help & small

        # Copy every row of the picked ones onto the end
        self.densification_postfix(self._xyz[picked], self._features_dc[picked], self._features_rest[picked],
                                   self._opacity[picked], self._scaling[picked], self._rotation[picked],
                                   self.tmp_radii[picked])

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size, radii):
        # Alfonso - density control
        # One full run, train.py calls this every 100 iterations
        # Average pull per Gaussian, 0 if it was never seen
        avg_pull = self.xyz_gradient_accum / self.denom
        avg_pull[avg_pull.isnan()] = 0.0

        # Remember the screen radii, then copy the small ones and split the big ones
        self.tmp_radii = radii
        self.densify_and_clone(avg_pull, max_grad, extent)
        self.densify_and_split(avg_pull, max_grad, extent)

        # Too faint to matter
        delete = (self.get_opacity < min_opacity).squeeze()
        if max_screen_size:
            # After the first opacity reset, huge ones go too
            huge_on_screen = self.max_radii2D > max_screen_size
            huge_in_scene = self.get_scaling.max(dim=1).values > 0.1 * extent
            delete = delete | huge_on_screen | huge_in_scene
        self.prune_points(delete)

        # Done: drop the radii and free unused GPU memory
        self.tmp_radii = None
        torch.cuda.empty_cache()

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        # Alfonso - density control
        # Flatten the visible list so [K] and [K,1] both work
        update_filter = update_filter.reshape(-1)
        # Pull on each visible Gaussian's screen position (x, y only)
        g = viewspace_point_tensor.grad[update_filter, :2]
        # Length of the pull: sqrt(x^2 + y^2)
        length = torch.sqrt((g * g).sum(dim=1, keepdim=True))
        # Add it to the running total, and count one more look
        self.xyz_gradient_accum[update_filter] += length
        self.denom[update_filter] += 1
