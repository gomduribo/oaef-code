"""nvdiffrast-based CAD renderer with Lambert / spotlight shading.

Vendored (copied) from our multi-view pose codebase (nvdr_view.py) so
CCMP is self-contained. Deps: torch, nvdiffrast, trimesh, PIL, numpy.

Produces (rgb, depth, mask) on-the-fly for any cam-from-object pose.
Fast (~2-5ms/render) and matches GoTrack training distribution
much better than the Python flat-shaded rasterizer in render_track.py.

Albedo source priority (auto-detected at load time):
  1. UV + texture image (PLY+TextureFile / OBJ+MTL+map_Kd / PLY + side-car .png)
  2. Per-vertex RGB color  (PLY ColorVisuals, e.g. T-LESS models_reconst/)
  3. Uniform 0.7 gray      (fallback for geometry-only meshes such as
                             T-LESS models_cad/ / models_eval/)
All three paths go through the same Lambert + optional spotlight shading
so the downstream DINO/silhouette pipeline sees consistent RGB output.
"""
from __future__ import annotations
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import nvdiffrast.torch as dr
import trimesh
from PIL import Image


class NvdrView:
    """One-object textured renderer using nvdiffrast (CUDA).

    Args:
        ply_path: BOP-format PLY (mm) with TextureFile reference (.png next to .ply).
        gray_bg: if True, fill background with 128.
        ambient: ambient lighting strength [0, 1].
        diffuse: directional diffuse strength [0, 1].
    """

    def __init__(self, ply_path: str, gray_bg: bool = True,
                 ambient: float = 0.02, diffuse: float = 2.4,
                 device: str = "cuda",
                 use_spotlight: bool = True,
                 inner_cone_rad: float = 3.14159 / 16,
                 outer_cone_rad: float = 3.14159 / 6,
                 ref_distance_mm: float = 400.0,
                 mesh_unit_scale: float = 1.0):
        # ``mesh_unit_scale`` multiplies the loaded vertex coordinates so the
        # internal mesh always lives in millimetres regardless of the source
        # file's native units. Set 1000.0 when the mesh is stored in metres
        # (so projection/spotlight/clip-plane constants — all hard-coded in
        # millimetres — stay consistent). Default 1.0 preserves the original
        # BOP/PLY behaviour where meshes are already in mm.
        # Match GoTrack's open-source PyrenderRasterizer:
        #   ambient_light = 0.02
        #   SpotLight at camera (intensity 2.4, innerCone π/16, outerCone π/6)
        # When use_spotlight=True we mimic exact pyrender SpotLight semantics:
        #   - Cone falloff: smoothstep(cos(outer), cos(inner), cos(angle))
        #   - Distance attenuation: (ref_distance / point_distance)^2
        # Otherwise: pure Lambert directional.
        self.gray_bg = gray_bg
        self.ambient = float(ambient)
        self.diffuse = float(diffuse)
        # Optional post-shade transforms (set by load_calibration if available).
        self.gamma = 1.0                       # shade^gamma applied
        self.color_shift = (1.0, 1.0, 1.0)     # per-channel multiplier
        self.device = device
        self.use_spotlight = bool(use_spotlight)
        self.cos_inner = float(np.cos(inner_cone_rad))
        self.cos_outer = float(np.cos(outer_cone_rad))
        self.ref_distance = float(ref_distance_mm)

        m = trimesh.load(str(ply_path), force="mesh")
        self.mesh_unit_scale = float(mesh_unit_scale)
        verts_np = (np.asarray(m.vertices, dtype=np.float32)
                    * self.mesh_unit_scale)
        self.verts = torch.from_numpy(verts_np).to(device)                   # (V, 3) mm
        self.faces = torch.from_numpy(m.faces.astype(np.int32)).to(device)   # (F, 3)
        # Per-vertex normals (smooth)
        if hasattr(m, "vertex_normals") and m.vertex_normals is not None \
                and len(m.vertex_normals) == len(m.vertices):
            normals_np = np.asarray(m.vertex_normals, dtype=np.float32)
        else:
            normals_np = np.asarray(m.vertices_normals, dtype=np.float32)
        self.normals = torch.from_numpy(normals_np).to(device)               # (V, 3)

        # ---- Albedo source: prefer texture, else vertex color, else gray ----
        # (1) Texture path: needs UV + a texture image (material or sidecar PNG).
        uv_np = (np.asarray(m.visual.uv, dtype=np.float32)
                 if hasattr(m.visual, "uv") and m.visual.uv is not None
                 else None)
        tex = None
        if uv_np is not None:
            if hasattr(m.visual, "material") \
                    and getattr(m.visual.material, "image", None) is not None:
                tex = np.array(m.visual.material.image)
            if tex is None:
                png = Path(ply_path).with_suffix(".png")
                if png.exists():
                    tex = np.array(Image.open(png))

        self.has_texture = (uv_np is not None) and (tex is not None)
        if self.has_texture:
            # nvdiffrast expects UV with v in [0, 1] (texture loaded as is).
            self.uv = torch.from_numpy(uv_np).to(device)                      # (V, 2)
            if tex.shape[2] == 4:
                tex = tex[..., :3]
            # PLY uv with v=0 at bottom, texture loaded with v=0 at top.
            # dr.texture wants v=0 at top of texture passed in, so flip once.
            tex_flipped = np.ascontiguousarray(tex[::-1])
            self.tex = torch.from_numpy(
                tex_flipped.astype(np.float32) / 255.0).to(device)
            self.vcolor = None
        else:
            # (2) Vertex color path: any per-vertex RGB(A) the mesh carries.
            vc_np = None
            if hasattr(m.visual, "vertex_colors") \
                    and m.visual.vertex_colors is not None \
                    and len(m.visual.vertex_colors) == len(m.vertices):
                vc_np = (np.asarray(m.visual.vertex_colors,
                                     dtype=np.float32)[:, :3] / 255.0)
            if vc_np is None:
                # (3) Final fallback: uniform 0.7 gray. Replicated per-vertex
                # so dr.interpolate uses the same code path as path (2).
                vc_np = np.full((len(m.vertices), 3), 0.7, dtype=np.float32)
            self.vcolor = torch.from_numpy(
                np.ascontiguousarray(vc_np.astype(np.float32))).to(device)    # (V, 3)
            self.uv = None
            self.tex = None
            print(f"NvdrView: vertex-color mode for {ply_path} "
                  f"(no UV/texture; using "
                  f"{'mesh vertex_colors' if vc_np.std() > 1e-4 else 'uniform 0.7 gray'})")

        self.ctx = dr.RasterizeCudaContext()

    def render_torch(self, R_co, t_co, K, H, W,
                      ambient=None, diffuse=None,
                      gamma=None, color_shift=None,
                      gray_bg=None):
        """Differentiable render. Returns (rgb_HW3, depth_HW, mask_HW) torch.

        Args:
            R_co, t_co, K: numpy or torch (no grad needed for these in calib).
            H, W: int output resolution.
            ambient, diffuse, gamma: scalar torch.Tensor (with grad if calib).
                If None, falls back to self.{ambient,diffuse} (floats, no grad).
            color_shift: (3,) torch.Tensor multiplier on RGB (with grad).
            gray_bg: bool override (default self.gray_bg).
        Returns:
            rgb: (H, W, 3) torch float in [0, 1] — differentiable.
            depth: (H, W) torch float32 mm.
            mask: (H, W) torch bool.
        """
        device = self.device
        Rt = (R_co if torch.is_tensor(R_co)
              else torch.tensor(R_co, dtype=torch.float32, device=device))
        tt = (t_co if torch.is_tensor(t_co)
              else torch.tensor(np.asarray(t_co).flatten(),
                                  dtype=torch.float32, device=device))

        pts_cam = ((Rt @ self.verts.T).T + tt[None]).contiguous()
        normals_cam = (Rt @ self.normals.T).T.contiguous()

        fx = float(K[0, 0]); fy = float(K[1, 1])
        cx = float(K[0, 2]); cy = float(K[1, 2])
        x = pts_cam[:, 0]; y = pts_cam[:, 1]; z = pts_cam[:, 2]
        u = fx * x / z + cx
        v = fy * y / z + cy
        x_ndc = 2 * u / W - 1
        y_ndc = 2 * v / H - 1
        z_near, z_far = 10.0, 10000.0
        z_ndc = (z * (z_far + z_near) - 2 * z_far * z_near) / \
                (z * (z_far - z_near))
        w = z
        clip = torch.stack([x_ndc * w, y_ndc * w, z_ndc * w, w],
                            dim=1)[None].contiguous()

        rast, _ = dr.rasterize(self.ctx, clip, self.faces,
                                resolution=(H, W))
        if self.has_texture:
            uv_interp, _ = dr.interpolate(self.uv[None], rast, self.faces)
            color_tex = dr.texture(self.tex[None], uv_interp,
                                    filter_mode="linear")[0]   # (H, W, 3) [0,1]
        else:
            color_interp, _ = dr.interpolate(
                self.vcolor[None].contiguous(), rast, self.faces)
            color_tex = color_interp[0]                          # (H, W, 3) [0,1]

        # Lambert diffuse (light from camera +Z)
        light_dir = torch.tensor([0., 0., 1.], device=device)
        n_interp, _ = dr.interpolate(normals_cam[None], rast, self.faces)
        n_interp = n_interp[0]
        n_norm = torch.norm(n_interp, dim=-1, keepdim=True).clamp_min(1e-8)
        n_unit = n_interp / n_norm
        ndotl = (-(n_unit * light_dir[None, None, :]).sum(-1)).clamp_min(0)

        # Lighting params (default to scalar self.* if not provided)
        amb = ambient if ambient is not None \
              else torch.tensor(float(self.ambient), device=device)
        diff = diffuse if diffuse is not None \
               else torch.tensor(float(self.diffuse), device=device)
        shade = amb + diff * ndotl                          # (H, W)
        rgb_lit = color_tex * shade.unsqueeze(-1)            # (H, W, 3)

        if gamma is not None:
            rgb_lit = (rgb_lit.clamp_min(0) + 1e-6) ** gamma
        if color_shift is not None:
            rgb_lit = rgb_lit * color_shift[None, None, :]
        rgb_lit = rgb_lit.clamp(0, 1)

        mask_t = (rast[0, ..., 3] > 0)
        z_attr = z[None, :, None].contiguous()
        z_interp, _ = dr.interpolate(z_attr, rast, self.faces)
        depth_t = z_interp[0, ..., 0]

        use_gray = self.gray_bg if gray_bg is None else gray_bg
        if use_gray:
            bg = torch.full_like(rgb_lit, 128. / 255.)
            rgb_out = torch.where(mask_t.unsqueeze(-1), rgb_lit, bg)
        else:
            rgb_out = rgb_lit
        # Zero-depth where empty
        depth_t = torch.where(mask_t, depth_t,
                                torch.zeros_like(depth_t))
        return rgb_out, depth_t, mask_t

    @torch.no_grad()
    def render(self, R_co: np.ndarray, t_co: np.ndarray,
                K: np.ndarray, H: int, W: int,
                light_dir_cam: np.ndarray = None
                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Render at given pose.

        Args:
            R_co, t_co: cam-from-object pose (mm).
            K: 3×3 intrinsics for resolution (H, W).
            light_dir_cam: optional directional light in cam frame (default: from camera).
        Returns:
            rgb: (H, W, 3) uint8.
            depth: (H, W) float32 mm.
            mask: (H, W) bool.
        """
        device = self.device
        Rt = torch.tensor(R_co, dtype=torch.float32, device=device)
        tt = torch.tensor(np.asarray(t_co).flatten(),
                          dtype=torch.float32, device=device)
        # Transform verts and normals to cam frame
        pts_cam = ((Rt @ self.verts.T).T + tt[None]).contiguous()
        normals_cam = (Rt @ self.normals.T).T.contiguous()

        # Project to clip space
        fx = float(K[0, 0]); fy = float(K[1, 1])
        cx = float(K[0, 2]); cy = float(K[1, 2])
        x = pts_cam[:, 0]; y = pts_cam[:, 1]; z = pts_cam[:, 2]
        u = fx * x / z + cx
        v = fy * y / z + cy
        # NDC convention matches OpenCV's y-down (no flip needed for our setup)
        x_ndc = 2 * u / W - 1
        y_ndc = 2 * v / H - 1
        z_near, z_far = 10.0, 10000.0
        z_ndc = (z * (z_far + z_near) - 2 * z_far * z_near) / (z * (z_far - z_near))
        w = z
        clip = torch.stack([x_ndc * w, y_ndc * w, z_ndc * w, w], dim=1)[None].contiguous()

        rast, _ = dr.rasterize(self.ctx, clip, self.faces, resolution=(H, W))
        # rast[..., 3] is triangle id (0 = empty), [..., 0:2] = barycentric

        if self.has_texture:
            uv_interp, _ = dr.interpolate(self.uv[None], rast, self.faces)
            color_tex = dr.texture(self.tex[None], uv_interp,
                                    filter_mode="linear")[0]  # (H, W, 3)
        else:
            color_interp, _ = dr.interpolate(
                self.vcolor[None].contiguous(), rast, self.faces)
            color_tex = color_interp[0]                         # (H, W, 3)

        # Lambert shading
        if light_dir_cam is None:
            # Light at camera position, shining toward object (+Z dir).
            # max(-N.z, 0) bright when surface faces camera (N.z < 0).
            light_dir = torch.tensor([0., 0., 1.], device=device)
        else:
            light_dir = torch.tensor(light_dir_cam, device=device,
                                       dtype=torch.float32)
            light_dir = light_dir / light_dir.norm()
        # Interpolate normals
        n_interp, _ = dr.interpolate(normals_cam[None], rast, self.faces)
        n_interp = n_interp[0]   # (H, W, 3)
        n_norm = torch.norm(n_interp, dim=-1, keepdim=True).clamp_min(1e-8)
        n_unit = n_interp / n_norm
        ndotl = (-(n_unit * light_dir[None, None, :]).sum(-1)).clamp_min(0)  # (H, W)

        if self.use_spotlight:
            # pyrender SpotLight: cone falloff + 1/r² distance attenuation
            # Per-pixel point in cam frame:
            pts_attr = pts_cam[None].contiguous()         # (1, V, 3)
            pts_interp, _ = dr.interpolate(pts_attr, rast, self.faces)
            pts_xyz = pts_interp[0]                        # (H, W, 3)
            # Distance from camera origin
            dist = torch.norm(pts_xyz, dim=-1).clamp_min(1.0)   # (H, W) mm
            # cos(angle from optical axis +Z): direction TO point = pts_xyz/dist
            # cos(theta) = z / |pts|
            cos_theta = (pts_xyz[..., 2] / dist).clamp(-1.0, 1.0)
            # Smoothstep between outer (low cos) and inner (high cos) cones
            t = ((cos_theta - self.cos_outer) /
                 max(self.cos_inner - self.cos_outer, 1e-6)).clamp(0, 1)
            cone = t * t * (3 - 2 * t)
            # Distance attenuation (relative to reference distance)
            atten = (self.ref_distance / dist) ** 2
            spot = cone * atten
            shade = self.ambient + self.diffuse * ndotl * spot
        else:
            shade = self.ambient + self.diffuse * ndotl
        rgb_lit = color_tex * shade.unsqueeze(-1)
        # Calibrated post-shade transforms (gamma + per-channel color shift)
        if self.gamma != 1.0:
            rgb_lit = (rgb_lit.clamp_min(0) + 1e-6) ** self.gamma
        if any(c != 1.0 for c in self.color_shift):
            cs = torch.tensor(self.color_shift, device=device, dtype=torch.float32)
            rgb_lit = rgb_lit * cs[None, None, :]
        rgb_lit = rgb_lit.clamp(0, 1)

        rgb = (rgb_lit * 255).round().to(torch.uint8).cpu().numpy()
        mask = (rast[0, ..., 3] > 0).cpu().numpy()
        # Depth in mm: interp z-coord (z is +ve away from cam in cam frame mm)
        z_attr = z[None, :, None].contiguous()
        z_interp, _ = dr.interpolate(z_attr, rast, self.faces)
        depth = z_interp[0, ..., 0].cpu().numpy()
        depth[~mask] = 0.0
        if self.gray_bg:
            rgb_out = rgb.copy()
            rgb_out[~mask] = 128
            return rgb_out, depth, mask
        return rgb, depth, mask

    @torch.no_grad()
    def render_batch(self, R_co_batch: np.ndarray,
                      t_co_batch: np.ndarray,
                      K_batch: np.ndarray,
                      H: int, W: int):
        """Batched render of B poses sharing the same mesh + resolution.

        nvdiffrast's `dr.rasterize` / `dr.texture` / `dr.interpolate` all
        accept a leading batch dim, so we can fold the per-(b, v) Python
        loop into one CUDA launch — saves the per-call launch overhead
        (~1-2 ms × B) which is meaningful when B ≈ 16.

        Per-pose lighting follows the same Lambert path as `render` (no
        spotlight). Lighting params are read from `self.{ambient, diffuse,
        gamma, color_shift, gray_bg}` (constants for the lifetime of the
        instance — matches Stage A refresh / Stage B verify usage).

        Args:
            R_co_batch: (B, 3, 3) np.float32 — cam-from-object rotation.
            t_co_batch: (B, 3) np.float32 — cam-from-object translation (mm).
            K_batch:    (B, 3, 3) np.float32 — per-pose intrinsics (pixels).
            H, W:       int, shared output resolution.

        Returns:
            rgb:   (B, H, W, 3) np.uint8
            depth: (B, H, W) np.float32 (mm; 0 where empty)
            mask:  (B, H, W) np.bool_
        """
        device = self.device
        B = int(R_co_batch.shape[0])
        Rb = torch.as_tensor(R_co_batch, dtype=torch.float32, device=device)
        tb = torch.as_tensor(t_co_batch, dtype=torch.float32, device=device)
        Kb = torch.as_tensor(K_batch, dtype=torch.float32, device=device)

        # Transform vertices: (B, V, 3) = (B, 3, 3) @ (1, 3, V) + (B, 1, 3)
        pts_cam = (torch.einsum('bij,vj->bvi', Rb, self.verts)
                    + tb.unsqueeze(1)).contiguous()
        normals_cam = (torch.einsum('bij,vj->bvi',
                                      Rb, self.normals)).contiguous()

        # Project per-pose with K_batch
        fx = Kb[:, 0, 0].view(B, 1)
        fy = Kb[:, 1, 1].view(B, 1)
        cx = Kb[:, 0, 2].view(B, 1)
        cy = Kb[:, 1, 2].view(B, 1)
        x = pts_cam[:, :, 0]; y = pts_cam[:, :, 1]; z = pts_cam[:, :, 2]
        u = fx * x / z + cx
        v = fy * y / z + cy
        x_ndc = 2 * u / W - 1
        y_ndc = 2 * v / H - 1
        z_near, z_far = 10.0, 10000.0
        z_ndc = ((z * (z_far + z_near) - 2 * z_far * z_near)
                 / (z * (z_far - z_near)))
        w = z
        clip = torch.stack(
            [x_ndc * w, y_ndc * w, z_ndc * w, w], dim=2).contiguous()  # (B, V, 4)

        # Batched rasterize: rast (B, H, W, 4)
        rast, _ = dr.rasterize(self.ctx, clip, self.faces,
                                resolution=(H, W))

        if self.has_texture:
            # uv attr broadcast across batch via (1, V, 2)
            uv_interp, _ = dr.interpolate(self.uv[None], rast, self.faces)
            # texture batched via tex (1, Ht, Wt, 3) auto-broadcast
            color_tex = dr.texture(self.tex[None], uv_interp,
                                    filter_mode="linear")           # (B, H, W, 3)
        else:
            color_interp, _ = dr.interpolate(
                self.vcolor[None].contiguous(), rast, self.faces)
            color_tex = color_interp                                # (B, H, W, 3)

        # Lambert shading per-pose (normals differ per pose)
        n_interp, _ = dr.interpolate(normals_cam, rast, self.faces)  # (B, H, W, 3)
        n_norm = torch.norm(n_interp, dim=-1, keepdim=True).clamp_min(1e-8)
        n_unit = n_interp / n_norm
        light_dir = torch.tensor([0., 0., 1.], device=device)
        ndotl = (-(n_unit * light_dir[None, None, None, :])
                 .sum(-1)).clamp_min(0)                              # (B, H, W)
        shade = self.ambient + self.diffuse * ndotl                  # (B, H, W)
        rgb_lit = color_tex * shade.unsqueeze(-1)
        if self.gamma != 1.0:
            rgb_lit = (rgb_lit.clamp_min(0) + 1e-6) ** self.gamma
        if any(c != 1.0 for c in self.color_shift):
            cs = torch.tensor(self.color_shift, device=device,
                               dtype=torch.float32)
            rgb_lit = rgb_lit * cs[None, None, None, :]
        rgb_lit = rgb_lit.clamp(0, 1)

        rgb = (rgb_lit * 255).round().to(torch.uint8)                # (B, H, W, 3)
        mask = (rast[..., 3] > 0)                                     # (B, H, W)
        z_attr = z.unsqueeze(-1).contiguous()                         # (B, V, 1)
        z_interp, _ = dr.interpolate(z_attr, rast, self.faces)        # (B, H, W, 1)
        depth = z_interp[..., 0]                                      # (B, H, W)
        depth = torch.where(mask, depth, torch.zeros_like(depth))

        if self.gray_bg:
            rgb = torch.where(mask.unsqueeze(-1),
                              rgb, torch.full_like(rgb, 128))

        return (rgb.cpu().numpy(),
                depth.cpu().numpy(),
                mask.cpu().numpy())
