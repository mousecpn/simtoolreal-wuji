"""Differentiable batched SO(3) math and analytical Kuka iiwa14 + Left Sharpa FK."""
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET

import torch
from torch import nn


def quat_xyzw_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """Convert xyzw quaternions (..., 4) to rotation matrices (..., 3, 3)."""
    qf = q.float()
    norm = qf.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    qf = qf / norm
    x, y, z, w = qf.unbind(dim=-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    row0 = torch.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], dim=-1)
    row1 = torch.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], dim=-1)
    row2 = torch.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def rotmat_to_rot6d(R: torch.Tensor) -> torch.Tensor:
    """Flatten first two columns of rotation matrices (..., 3, 3) into (..., 6)."""
    return torch.cat([R[..., :, 0], R[..., :, 1]], dim=-1)


def rot6d_to_rotmat(r6: torch.Tensor) -> torch.Tensor:
    """Gram-Schmidt orthonormalization from 6D representation (..., 6) to SO(3) (..., 3, 3)."""
    r6f = r6.float()
    a1 = r6f[..., :3]
    a2 = r6f[..., 3:6]
    b1 = a1 / a1.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    proj = (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = a2 - proj
    b2 = b2 / b2.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


def rotvec_to_rotmat(rv: torch.Tensor) -> torch.Tensor:
    """Rodrigues formula mapping axis-angle rotation vectors (..., 3) to SO(3) (..., 3, 3)."""
    rvf = rv.float()
    theta_sq = (rvf * rvf).sum(dim=-1, keepdim=True)
    theta = torch.sqrt(theta_sq + 1e-12)
    small = theta < 1e-4
    # Stable Taylor coefficients near theta -> 0: sin(t)/t ~ 1 - t^2/6, (1-cos(t))/t^2 ~ 0.5 - t^2/24
    k1 = torch.where(small, 1.0 - theta_sq / 6.0, torch.sin(theta) / theta)
    k2 = torch.where(small, 0.5 - theta_sq / 24.0, (1.0 - torch.cos(theta)) / (theta_sq + 1e-12))

    vx, vy, vz = rvf.unbind(dim=-1)
    zero = torch.zeros_like(vx)
    K = torch.stack(
        [
            torch.stack([zero, -vz, vy], dim=-1),
            torch.stack([vz, zero, -vx], dim=-1),
            torch.stack([-vy, vx, zero], dim=-1),
        ],
        dim=-2,
    )
    eye = torch.eye(3, dtype=rvf.dtype, device=rvf.device).expand_as(K)
    return eye + k1[..., None] * K + k2[..., None] * (K @ K)


def rotmat_geodesic_deg(R1: torch.Tensor, R2: torch.Tensor) -> torch.Tensor:
    """Compute SO(3) geodesic angular difference in degrees between (..., 3, 3) matrices."""
    rel = R1.float().transpose(-1, -2) @ R2.float()
    vee = torch.stack(
        [
            rel[..., 2, 1] - rel[..., 1, 2],
            rel[..., 0, 2] - rel[..., 2, 0],
            rel[..., 1, 0] - rel[..., 0, 1],
        ],
        dim=-1,
    )
    cos2 = rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2] - 1.0
    return torch.atan2(vee.norm(dim=-1), cos2) * (180.0 / 3.141592653589793)


def rotmat_to_quat_xyzw(R: torch.Tensor, ref_quat: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Differentiable Shepperd's method converting (..., 3, 3) rotation matrices to xyzw quaternions (..., 4)."""
    rf = R.float()
    m00, m01, m02 = rf[..., 0, 0], rf[..., 0, 1], rf[..., 0, 2]
    m10, m11, m12 = rf[..., 1, 0], rf[..., 1, 1], rf[..., 1, 2]
    m20, m21, m22 = rf[..., 2, 0], rf[..., 2, 1], rf[..., 2, 2]
    tr = m00 + m11 + m22

    # Compute all 4 branches with safe clamps before sqrt so inactive branches never produce NaN grads.
    s0 = 2.0 * torch.sqrt((1.0 + tr).clamp(min=1e-8))
    q0 = torch.stack([(m21 - m12) / s0, (m02 - m20) / s0, (m10 - m01) / s0, 0.25 * s0], dim=-1)

    s1 = 2.0 * torch.sqrt((1.0 + m00 - m11 - m22).clamp(min=1e-8))
    q1 = torch.stack([0.25 * s1, (m01 + m10) / s1, (m02 + m20) / s1, (m21 - m12) / s1], dim=-1)

    s2 = 2.0 * torch.sqrt((1.0 + m11 - m00 - m22).clamp(min=1e-8))
    q2 = torch.stack([(m01 + m10) / s2, 0.25 * s2, (m12 + m21) / s2, (m02 - m20) / s2], dim=-1)

    s3 = 2.0 * torch.sqrt((1.0 + m22 - m00 - m11).clamp(min=1e-8))
    q3 = torch.stack([(m02 + m20) / s3, (m12 + m21) / s3, 0.25 * s3, (m10 - m01) / s3], dim=-1)

    q23 = torch.where((m11 >= m22).unsqueeze(-1), q2, q3)
    q123 = torch.where(((m00 >= m11) & (m00 >= m22)).unsqueeze(-1), q1, q23)
    q = torch.where((tr > 0.0).unsqueeze(-1), q0, q123)
    q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    if ref_quat is not None:
        sign = torch.where((q * ref_quat.float()).sum(dim=-1, keepdim=True) < 0.0, -1.0, 1.0)
        q = q * sign
    return q


def rotmat_delta_to_angvel(R_prev: torch.Tensor, R_next: torch.Tensor, dt: float) -> torch.Tensor:
    """Differentiable finite-difference world-frame angular velocity from consecutive rotation matrices."""
    dR = R_next.float() @ R_prev.float().transpose(-1, -2)
    skew = 0.5 * (dR - dR.transpose(-1, -2))
    return torch.stack([skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0]], dim=-1) / float(dt)


def rpy_to_rotmat(rpy: Sequence[float]) -> torch.Tensor:
    """Convert URDF fixed-axis XYZ (roll, pitch, yaw) Euler angles to 3x3 rotation matrix."""
    r, p, y = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cr, sr = torch.cos(torch.tensor(r)), torch.sin(torch.tensor(r))
    cp, sp = torch.cos(torch.tensor(p)), torch.sin(torch.tensor(p))
    cy, sy = torch.cos(torch.tensor(y)), torch.sin(torch.tensor(y))
    rx = torch.tensor([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=torch.float32)
    ry = torch.tensor([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=torch.float32)
    rz = torch.tensor([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
    return rz @ ry @ rx


class LeftSharpaKukaFK(nn.Module):
    """Exact differentiable batched forward kinematics for iiwa14 + Left Sharpa fingertips."""

    def __init__(
        self,
        urdf_path: Path,
        dof_names: Sequence[str],
        fingertip_links: Sequence[str],
        fingertip_offsets: Sequence[Sequence[float]],
        base_pos: Sequence[float] = (0.0, 0.8, 0.0),
        base_quat_xyzw: Sequence[float] = (0.0, 0.0, 0.0, 1.0),
        palm_link: str = "iiwa14_link_7",
        palm_offset: Sequence[float] = (0.0, -0.02, 0.16),
    ):
        super().__init__()
        tree = ET.parse(str(urdf_path))
        root = tree.getroot()
        dof_to_idx: Dict[str, int] = {str(n): i for i, n in enumerate(dof_names)}

        joints_by_child: Dict[str, dict] = {}
        for j in root.findall("joint"):
            parent = j.find("parent").attrib["link"]
            child = j.find("child").attrib["link"]
            origin = j.find("origin")
            xyz = [float(v) for v in origin.attrib.get("xyz", "0 0 0").split()] if origin is not None else [0.0, 0.0, 0.0]
            rpy = [float(v) for v in origin.attrib.get("rpy", "0 0 0").split()] if origin is not None else [0.0, 0.0, 0.0]
            axis_el = j.find("axis")
            axis = [float(v) for v in axis_el.attrib.get("xyz", "0 0 1").split()] if axis_el is not None else [0.0, 0.0, 1.0]
            jtype = j.attrib["type"]
            jname = j.attrib["name"]
            if jtype == "fixed":
                dof_idx = -1
            else:
                if jname not in dof_to_idx:
                    continue
                dof_idx = dof_to_idx[jname]
            joints_by_child[child] = dict(
                parent=parent,
                xyz=xyz,
                rpy=rpy,
                jtype=jtype,
                axis=axis,
                dof_idx=dof_idx,
            )

        # Collect only the links on paths from root to the requested fingertip links in topological order.
        needed_links: List[str] = []
        seen = set()

        def visit(link: str) -> None:
            if link in seen:
                return
            if link in joints_by_child:
                visit(joints_by_child[link]["parent"])
            seen.add(link)
            needed_links.append(link)

        for ft_link in fingertip_links:
            visit(ft_link)
        visit(palm_link)

        link_to_node = {name: idx for idx, name in enumerate(needed_links)}
        self.num_nodes = len(needed_links)
        self.num_dofs = len(dof_names)

        # Build step schedule for all non-root nodes in topological order.
        parent_ids: List[int] = []
        child_ids: List[int] = []
        dof_indices: List[int] = []
        r_origins: List[torch.Tensor] = []
        p_origins: List[torch.Tensor] = []
        axes: List[torch.Tensor] = []

        for link in needed_links[1:]:
            info = joints_by_child[link]
            parent_ids.append(link_to_node[info["parent"]])
            child_ids.append(link_to_node[link])
            dof_indices.append(info["dof_idx"])
            r_origins.append(rpy_to_rotmat(info["rpy"]))
            p_origins.append(torch.tensor(info["xyz"], dtype=torch.float32))
            ax = torch.tensor(info["axis"], dtype=torch.float32)
            ax_norm = ax.norm().clamp(min=1e-8)
            axes.append(ax / ax_norm)

        self.parent_ids = parent_ids
        self.child_ids = child_ids
        self.dof_indices = dof_indices
        self.fingertip_node_ids = [link_to_node[name] for name in fingertip_links]
        self.palm_node_id = link_to_node[palm_link]

        self.register_buffer("base_pos", torch.tensor(base_pos, dtype=torch.float32))
        self.register_buffer("base_rot", quat_xyzw_to_rotmat(torch.tensor(base_quat_xyzw, dtype=torch.float32)))
        self.register_buffer("r_origins", torch.stack(r_origins, dim=0))
        self.register_buffer("p_origins", torch.stack(p_origins, dim=0))
        self.register_buffer("axes", torch.stack(axes, dim=0))
        self.register_buffer("fingertip_offsets", torch.tensor(fingertip_offsets, dtype=torch.float32))
        self.register_buffer("palm_offset", torch.tensor(palm_offset, dtype=torch.float32))

    def forward_with_palm(
        self, q: torch.Tensor, ref_palm_quat: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute fingertip positions (B,5,3), palm_center_pos (B,3), palm_rot (B,3,3), palm_quat_xyzw (B,4)."""
        qf = q.float()
        bsz = qf.shape[0]
        rots: List[torch.Tensor] = [None] * self.num_nodes
        poss: List[torch.Tensor] = [None] * self.num_nodes
        rots[0] = self.base_rot.unsqueeze(0).expand(bsz, 3, 3)
        poss[0] = self.base_pos.unsqueeze(0).expand(bsz, 3)

        # Precompute all active revolute joint rotation matrices in one batched call.
        active_steps = [i for i, d in enumerate(self.dof_indices) if d >= 0]
        if active_steps:
            active_dofs = [self.dof_indices[i] for i in active_steps]
            angles = qf[:, active_dofs]  # (B, A)
            ax = self.axes[active_steps].unsqueeze(0)  # (1, A, 3)
            j_rots = rotvec_to_rotmat(ax * angles.unsqueeze(-1))  # (B, A, 3, 3)
            active_lookup = {step_i: k for k, step_i in enumerate(active_steps)}
        else:
            j_rots = None
            active_lookup = {}

        for step_i, (p_id, c_id, d_idx) in enumerate(zip(self.parent_ids, self.child_ids, self.dof_indices)):
            r_p = rots[p_id]
            p_p = poss[p_id]
            p_c = p_p + (r_p @ self.p_origins[step_i])
            r_c = r_p @ self.r_origins[step_i].unsqueeze(0)
            if d_idx >= 0:
                r_c = r_c @ j_rots[:, active_lookup[step_i]]
            rots[c_id] = r_c
            poss[c_id] = p_c

        ft_pos_list = []
        for k, node_id in enumerate(self.fingertip_node_ids):
            offset = self.fingertip_offsets[k]
            ft_world = poss[node_id] + (rots[node_id] @ offset)
            ft_pos_list.append(ft_world)
        ft_pos = torch.stack(ft_pos_list, dim=1)

        palm_rot = rots[self.palm_node_id]
        palm_center_pos = poss[self.palm_node_id] + (palm_rot @ self.palm_offset)
        palm_quat = rotmat_to_quat_xyzw(palm_rot, ref_quat=ref_palm_quat)
        return ft_pos, palm_center_pos, palm_rot, palm_quat

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        """Compute world-frame fingertip positions (B, num_fingertips, 3) from joint angles (B, num_dofs)."""
        return self.forward_with_palm(q)[0]
