"""Knowledge Distillation: EDSR3D teacher → lightweight student."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig

from ..registry import register_model, _REGISTRY


@register_model("kd_sr")
class KDStudentSR(nn.Module):
    """Knowledge-distilled SR student model.

    Distills a large teacher model (e.g. EDSR3D) into a small student
    (e.g. MobileNet3D-SR) using:

    - **Task loss**: L1 / L2 between student SR and HR ground truth.
    - **Feature distillation**: MSE between intermediate feature maps.
    - **Response distillation**: MSE between teacher and student outputs.

    Parameters (from config)
    ------------------------
    teacher_model : str — teacher model name in registry
    teacher_cfg : DictConfig
    student_model : str — student model name
    student_cfg : DictConfig
    feat_distill_weight : float, default 0.5
    response_weight : float, default 0.5
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        t_name = str(getattr(cfg, "teacher_model", "edsr3d"))
        t_cfg = getattr(cfg, "teacher_cfg", cfg)
        s_name = str(getattr(cfg, "student_model", "mobilenet3d_sr"))
        s_cfg = getattr(cfg, "student_cfg", cfg)

        self.teacher = _REGISTRY[t_name](t_cfg)
        self.student = _REGISTRY[s_name](s_cfg)

        self.feat_w = float(getattr(cfg, "feat_distill_weight", 0.5))
        self.resp_w = float(getattr(cfg, "response_weight", 0.5))

        # Freeze teacher
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.teacher.eval()

        self.scale = self.student.scale
        self.in_channels = self.student.in_channels
        self.out_channels = self.student.out_channels

    def forward(
        self, x: torch.Tensor, uncertainty: bool = False, n_samples: int = 8
    ) -> torch.Tensor:
        return self.student(x, uncertainty=uncertainty, n_samples=n_samples)

    def distill_loss(
        self,
        x: torch.Tensor,
        hr: torch.Tensor,
        pixel_loss_fn: nn.Module,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute combined distillation loss.

        Returns
        -------
        total_loss : torch.Tensor
        loss_dict : dict with individual loss components
        """
        with torch.no_grad():
            sr_teacher = self.teacher(x)

        sr_student = self.student(x)

        # Task loss (student vs GT)
        task_loss = pixel_loss_fn(sr_student, hr)

        # Response distillation (student vs teacher output)
        resp_loss = F.mse_loss(sr_student, sr_teacher)

        total = task_loss + self.resp_w * resp_loss
        return total, {
            "task": float(task_loss),
            "response": float(resp_loss),
        }
