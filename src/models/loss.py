import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple


class SEDLoss(nn.Module):
    """
    声音事件检测损失函数
    支持强标签（帧级）和弱标签（音频级）的组合损失
    """
    
    def __init__(
        self,
        frame_weight: float = 1.0,
        weak_weight: float = 0.5,
        pos_weight: Optional[torch.Tensor] = None,
        use_focal_loss: bool = False,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0
    ):
        super().__init__()
        
        self.frame_weight = frame_weight
        self.weak_weight = weak_weight
        self.pos_weight = pos_weight
        self.use_focal_loss = use_focal_loss
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        
        # 二元交叉熵损失（用于多标签分类）
        self.bce_with_logits = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction='none')
    
    def focal_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        alpha: float = 0.25,
        gamma: float = 2.0
    ) -> torch.Tensor:
        """
        Focal Loss
        用于解决类别不平衡问题
        Args:
            logits: 模型输出的logits
            targets: 目标标签
            alpha: 平衡因子
            gamma: 聚焦参数
        
        Returns:
            loss: Focal Loss值
        """
        bce_loss = self.bce_with_logits(logits, targets)
        
        # 计算概率
        probs = torch.sigmoid(logits)
        
        # 计算聚焦因子
        pt = torch.where(targets == 1, probs, 1 - probs)
        focal_factor = (1 - pt) ** gamma
        
        # 应用alpha平衡
        if alpha is not None:
            alpha_t = torch.where(targets == 1, alpha, 1 - alpha)
            focal_factor = alpha_t * focal_factor
        
        loss = focal_factor * bce_loss
        return loss
    
    def forward(
        self,
        frame_preds: torch.Tensor,
        frame_targets: torch.Tensor,
        weak_preds: Optional[torch.Tensor] = None,
        weak_targets: Optional[torch.Tensor] = None,
        is_weakly_labeled: Optional[torch.Tensor] = None,
        has_missing_labels: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        计算损失
        Args:
            frame_preds: 帧级预测 (batch_size, n_frames, n_classes)
            frame_targets: 帧级目标 (batch_size, n_frames, n_classes)
            weak_preds: 弱标签预测 (batch_size, n_classes)
            weak_targets: 弱标签目标 (batch_size, n_classes)
            is_weakly_labeled: 是否为弱标签数据 (batch_size,)
            has_missing_labels: 是否有缺失标签 (batch_size,)
        
        Returns:
            total_loss: 总损失
            loss_dict: 包含各部分损失的字典
        """
        batch_size = frame_preds.shape[0]
        device = frame_preds.device
        
        # 初始化掩码
        if is_weakly_labeled is None:
            is_weakly_labeled = torch.zeros(batch_size, dtype=torch.bool, device=device)
        
        if has_missing_labels is None:
            has_missing_labels = torch.zeros(batch_size, dtype=torch.bool, device=device)
        
        # 强标签掩码（非弱标签且无缺失标签）
        strong_mask = ~is_weakly_labeled & ~has_missing_labels
        
        # 弱标签掩码（弱标签数据）
        weak_mask = is_weakly_labeled
        
        # 无标签掩码（有缺失标签但非弱标签）
        unlabeled_mask = has_missing_labels & ~is_weakly_labeled
        
        loss_dict = {}
        total_loss = 0.0
        
        # 帧级损失（仅对强标签数据）
        if strong_mask.any():
            strong_frame_preds = frame_preds[strong_mask]
            strong_frame_targets = frame_targets[strong_mask]
            
            if self.use_focal_loss:
                frame_loss = self.focal_loss(
                    strong_frame_preds,
                    strong_frame_targets,
                    alpha=self.focal_alpha,
                    gamma=self.focal_gamma
                )
            else:
                frame_loss = self.bce_with_logits(strong_frame_preds, strong_frame_targets)
            
            frame_loss = frame_loss.mean()
            loss_dict['frame_loss'] = frame_loss
            total_loss = total_loss + self.frame_weight * frame_loss
        else:
            loss_dict['frame_loss'] = torch.tensor(0.0, device=device)
        
        # 弱标签损失
        if weak_preds is not None and weak_targets is not None:
            # 对弱标签数据使用弱标签损失
            if weak_mask.any():
                weak_preds_masked = weak_preds[weak_mask]
                weak_targets_masked = weak_targets[weak_mask]
                
                if self.use_focal_loss:
                    weak_loss = self.focal_loss(
                        weak_preds_masked,
                        weak_targets_masked,
                        alpha=self.focal_alpha,
                        gamma=self.focal_gamma
                    )
                else:
                    weak_loss = self.bce_with_logits(weak_preds_masked, weak_targets_masked)
                
                weak_loss = weak_loss.mean()
                loss_dict['weak_loss'] = weak_loss
                total_loss = total_loss + self.weak_weight * weak_loss
            else:
                loss_dict['weak_loss'] = torch.tensor(0.0, device=device)
            
            # 对强标签数据也可以使用弱标签损失（从强标签推导弱标签）
            if strong_mask.any() and 'weak_loss' not in loss_dict:
                # 从强标签推导弱标签（事件在任何帧出现则标记为存在）
                derived_weak_targets = (frame_targets[strong_mask].sum(dim=1) > 0).float()
                
                if self.use_focal_loss:
                    derived_weak_loss = self.focal_loss(
                        weak_preds[strong_mask],
                        derived_weak_targets,
                        alpha=self.focal_alpha,
                        gamma=self.focal_gamma
                    )
                else:
                    derived_weak_loss = self.bce_with_logits(
                        weak_preds[strong_mask],
                        derived_weak_targets
                    )
                
                derived_weak_loss = derived_weak_loss.mean()
                loss_dict['derived_weak_loss'] = derived_weak_loss
                total_loss = total_loss + self.weak_weight * derived_weak_loss
        
        loss_dict['total_loss'] = total_loss
        
        return total_loss, loss_dict


class ConsistencyLoss(nn.Module):
    """
    一致性损失
    用于半监督学习，强制学生模型和教师模型的预测一致
    """
    
    def __init__(
        self,
        consistency_type: str = "mse",
        threshold: float = 0.5,
        temperature: float = 1.0
    ):
        super().__init__()
        
        self.consistency_type = consistency_type
        self.threshold = threshold
        self.temperature = temperature
    
    def forward(
        self,
        student_preds: torch.Tensor,
        teacher_preds: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        计算一致性损失
        Args:
            student_preds: 学生模型预测
            teacher_preds: 教师模型预测（作为目标）
            mask: 掩码，用于选择哪些样本计算损失
        
        Returns:
            loss: 一致性损失
        """
        # 应用温度缩放
        student_preds_scaled = student_preds / self.temperature
        teacher_preds_scaled = teacher_preds / self.temperature
        
        # 计算概率
        student_probs = torch.sigmoid(student_preds_scaled)
        teacher_probs = torch.sigmoid(teacher_preds_scaled)
        
        if self.consistency_type == "mse":
            # 均方误差
            loss = F.mse_loss(student_probs, teacher_probs, reduction='none')
        elif self.consistency_type == "kl":
            # KL散度
            student_log_probs = F.logsigmoid(student_preds_scaled)
            teacher_log_probs = F.logsigmoid(teacher_preds_scaled)
            
            # 二分类KL散度
            loss = F.kl_div(
                student_log_probs,
                teacher_probs,
                reduction='none',
                log_target=False
            )
            # 补充另一类的KL散度
            loss_complement = F.kl_div(
                torch.log(1 - student_probs + 1e-8),
                1 - teacher_probs,
                reduction='none',
                log_target=False
            )
            loss = loss + loss_complement
        elif self.consistency_type == "bce":
            # 使用教师预测作为软标签的二元交叉熵
            loss = F.binary_cross_entropy_with_logits(
                student_preds_scaled,
                teacher_probs,
                reduction='none'
            )
        else:
            raise ValueError(f"Unknown consistency type: {self.consistency_type}")
        
        # 应用掩码
        if mask is not None:
            # 扩展掩码以匹配预测维度
            while mask.dim() < loss.dim():
                mask = mask.unsqueeze(-1)
            loss = loss * mask
        
        return loss.mean()


class SemiSupervisedLoss(nn.Module):
    """
    半监督损失函数
    结合监督损失和一致性损失
    """
    
    def __init__(
        self,
        sed_loss: SEDLoss,
        consistency_loss: ConsistencyLoss,
        consistency_weight: float = 1.0,
        consistency_rampup_epochs: int = 50
    ):
        super().__init__()
        
        self.sed_loss = sed_loss
        self.consistency_loss = consistency_loss
        self.consistency_weight = consistency_weight
        self.consistency_rampup_epochs = consistency_rampup_epochs
        
        self.current_epoch = 0
    
    def set_epoch(self, epoch: int):
        """设置当前轮次，用于一致性权重的rampup"""
        self.current_epoch = epoch
    
    def get_consistency_weight(self) -> float:
        """获取当前的一致性权重（带rampup）"""
        if self.current_epoch < self.consistency_rampup_epochs:
            # 线性rampup
            return self.consistency_weight * (self.current_epoch / self.consistency_rampup_epochs)
        else:
            return self.consistency_weight
    
    def forward(
        self,
        # 监督损失参数
        frame_preds: torch.Tensor,
        frame_targets: torch.Tensor,
        weak_preds: Optional[torch.Tensor] = None,
        weak_targets: Optional[torch.Tensor] = None,
        is_weakly_labeled: Optional[torch.Tensor] = None,
        has_missing_labels: Optional[torch.Tensor] = None,
        # 一致性损失参数
        student_frame_preds: Optional[torch.Tensor] = None,
        teacher_frame_preds: Optional[torch.Tensor] = None,
        student_weak_preds: Optional[torch.Tensor] = None,
        teacher_weak_preds: Optional[torch.Tensor] = None,
        unlabeled_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        计算半监督损失
        """
        device = frame_preds.device
        
        # 监督损失
        sup_loss, sup_loss_dict = self.sed_loss(
            frame_preds, frame_targets,
            weak_preds, weak_targets,
            is_weakly_labeled, has_missing_labels
        )
        
        loss_dict = {**sup_loss_dict}
        total_loss = sup_loss
        
        # 一致性损失（仅当有未标记数据时）
        if (student_frame_preds is not None and teacher_frame_preds is not None) or \
           (student_weak_preds is not None and teacher_weak_preds is not None):
            
            consistency_weight = self.get_consistency_weight()
            
            if consistency_weight > 0:
                consistency_loss_total = 0.0
                n_consistency_terms = 0
                
                # 帧级一致性损失
                if student_frame_preds is not None and teacher_frame_preds is not None:
                    frame_consistency_loss = self.consistency_loss(
                        student_frame_preds,
                        teacher_frame_preds,
                        unlabeled_mask
                    )
                    consistency_loss_total = consistency_loss_total + frame_consistency_loss
                    loss_dict['frame_consistency_loss'] = frame_consistency_loss
                    n_consistency_terms += 1
                
                # 弱标签一致性损失
                if student_weak_preds is not None and teacher_weak_preds is not None:
                    weak_consistency_loss = self.consistency_loss(
                        student_weak_preds,
                        teacher_weak_preds,
                        unlabeled_mask
                    )
                    consistency_loss_total = consistency_loss_total + weak_consistency_loss
                    loss_dict['weak_consistency_loss'] = weak_consistency_loss
                    n_consistency_terms += 1
                
                if n_consistency_terms > 0:
                    consistency_loss_total = consistency_loss_total / n_consistency_terms
                    total_loss = total_loss + consistency_weight * consistency_loss_total
                    loss_dict['consistency_weight'] = torch.tensor(consistency_weight, device=device)
        
        loss_dict['total_loss'] = total_loss
        
        return total_loss, loss_dict
