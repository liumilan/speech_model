import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Optional, Dict, List, Tuple, Any
from tqdm import tqdm
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
import json

from src.models.model import SEDModel, MeanTeacher, build_model
from src.models.loss import SEDLoss, ConsistencyLoss, SemiSupervisedLoss


class SEDMetrics:
    """声音事件检测指标计算"""
    
    def __init__(self, event_classes: List[str]):
        self.event_classes = event_classes
        self.n_classes = len(event_classes)
    
    def compute_frame_metrics(
        self,
        preds: np.ndarray,
        targets: np.ndarray,
        threshold: float = 0.5
    ) -> Dict[str, Any]:
        """
        计算帧级指标
        Args:
            preds: 预测概率 (n_samples, n_frames, n_classes)
            targets: 目标标签 (n_samples, n_frames, n_classes)
            threshold: 分类阈值
        
        Returns:
            metrics: 包含各种指标的字典
        """
        # 展平为 (n_samples * n_frames, n_classes)
        preds_flat = preds.reshape(-1, self.n_classes)
        targets_flat = targets.reshape(-1, self.n_classes)
        
        # 应用阈值
        preds_binary = (preds_flat > threshold).astype(int)
        
        metrics = {}
        
        # 计算整体指标
        precision, recall, f1, support = precision_recall_fscore_support(
            targets_flat, preds_binary, average='samples', zero_division=0
        )
        
        metrics['overall_precision'] = precision
        metrics['overall_recall'] = recall
        metrics['overall_f1'] = f1
        
        # 计算每类指标
        class_precision, class_recall, class_f1, class_support = precision_recall_fscore_support(
            targets_flat, preds_binary, average=None, zero_division=0
        )
        
        metrics['class_metrics'] = {}
        for i, cls in enumerate(self.event_classes):
            metrics['class_metrics'][cls] = {
                'precision': class_precision[i],
                'recall': class_recall[i],
                'f1': class_f1[i],
                'support': int(class_support[i])
            }
        
        # 计算AUC（如果可能）
        try:
            auc_scores = []
            for i in range(self.n_classes):
                if targets_flat[:, i].sum() > 0 and targets_flat[:, i].sum() < len(targets_flat):
                    auc = roc_auc_score(targets_flat[:, i], preds_flat[:, i])
                    auc_scores.append(auc)
            
            if auc_scores:
                metrics['mean_auc'] = np.mean(auc_scores)
        except Exception:
            pass
        
        return metrics
    
    def compute_weak_metrics(
        self,
        preds: np.ndarray,
        targets: np.ndarray,
        threshold: float = 0.5
    ) -> Dict[str, Any]:
        """
        计算弱标签指标（音频级）
        Args:
            preds: 预测概率 (n_samples, n_classes)
            targets: 目标标签 (n_samples, n_classes)
            threshold: 分类阈值
        
        Returns:
            metrics: 包含各种指标的字典
        """
        # 应用阈值
        preds_binary = (preds > threshold).astype(int)
        
        metrics = {}
        
        # 计算整体指标
        precision, recall, f1, support = precision_recall_fscore_support(
            targets, preds_binary, average='samples', zero_division=0
        )
        
        metrics['overall_precision'] = precision
        metrics['overall_recall'] = recall
        metrics['overall_f1'] = f1
        
        # 计算每类指标
        class_precision, class_recall, class_f1, class_support = precision_recall_fscore_support(
            targets, preds_binary, average=None, zero_division=0
        )
        
        metrics['class_metrics'] = {}
        for i, cls in enumerate(self.event_classes):
            metrics['class_metrics'][cls] = {
                'precision': class_precision[i],
                'recall': class_recall[i],
                'f1': class_f1[i],
                'support': int(class_support[i])
            }
        
        return metrics


class SEDTrainer:
    """
    声音事件检测训练器
    支持监督学习和半监督学习
    """
    
    def __init__(
        self,
        model: SEDModel,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        test_loader: Optional[DataLoader] = None,
        event_classes: List[str] = None,
        device: str = "cpu",
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-5,
        epochs: int = 100,
        early_stopping_patience: int = 20,
        save_dir: str = "./data/models",
        use_half_precision: bool = False,
        use_mean_teacher: bool = False,
        consistency_weight: float = 1.0,
        consistency_rampup_epochs: int = 50
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.event_classes = event_classes or []
        self.device = torch.device(device)
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.early_stopping_patience = early_stopping_patience
        self.save_dir = save_dir
        self.use_half_precision = use_half_precision
        self.use_mean_teacher = use_mean_teacher
        self.consistency_weight = consistency_weight
        self.consistency_rampup_epochs = consistency_rampup_epochs
        
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)
        
        # 移动模型到设备
        self.model = self.model.to(self.device)
        
        # Mean Teacher
        self.mean_teacher = None
        if use_mean_teacher:
            from copy import deepcopy
            teacher_model = deepcopy(model)
            self.mean_teacher = MeanTeacher(model, teacher_model)
            self.mean_teacher = self.mean_teacher.to(self.device)
        
        # 优化器
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # 学习率调度器
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='max',
            factor=0.5,
            patience=10,
            verbose=True
        )
        
        # 损失函数
        sed_loss = SEDLoss(
            frame_weight=1.0,
            weak_weight=0.5,
            use_focal_loss=True
        )
        
        if use_mean_teacher:
            consistency_loss = ConsistencyLoss(consistency_type="mse")
            self.criterion = SemiSupervisedLoss(
                sed_loss=sed_loss,
                consistency_loss=consistency_loss,
                consistency_weight=consistency_weight,
                consistency_rampup_epochs=consistency_rampup_epochs
            )
        else:
            self.criterion = sed_loss
        
        # 指标计算
        self.metrics = SEDMetrics(event_classes) if event_classes else None
        
        # 训练状态
        self.best_val_f1 = 0.0
        self.patience_counter = 0
        self.training_history = []
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """训练一个epoch"""
        self.model.train()
        
        if self.mean_teacher:
            self.criterion.set_epoch(epoch)
        
        total_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch + 1}/{self.epochs}")
        
        for batch in pbar:
            features = batch['features'].to(self.device)
            framewise_labels = batch['framewise_labels'].to(self.device)
            weak_labels = batch['weak_labels'].to(self.device)
            is_weakly_labeled = batch['is_weakly_labeled'].to(self.device)
            has_missing_labels = batch['has_missing_labels'].to(self.device)
            
            self.optimizer.zero_grad()
            
            if self.use_mean_teacher and self.mean_teacher is not None:
                # Mean Teacher前向传播
                (student_frame_preds, student_weak_preds), (teacher_frame_preds, teacher_weak_preds) = \
                    self.mean_teacher(features, features)
                
                # 未标记数据掩码
                unlabeled_mask = has_missing_labels & ~is_weakly_labeled
                
                # 计算半监督损失
                loss, loss_dict = self.criterion(
                    frame_preds=student_frame_preds,
                    frame_targets=framewise_labels,
                    weak_preds=student_weak_preds,
                    weak_targets=weak_labels,
                    is_weakly_labeled=is_weakly_labeled,
                    has_missing_labels=has_missing_labels,
                    student_frame_preds=student_frame_preds,
                    teacher_frame_preds=teacher_frame_preds,
                    student_weak_preds=student_weak_preds,
                    teacher_weak_preds=teacher_weak_preds,
                    unlabeled_mask=unlabeled_mask
                )
            else:
                # 监督学习
                frame_preds, weak_preds = self.model(features)
                
                loss, loss_dict = self.criterion(
                    frame_preds, framewise_labels,
                    weak_preds, weak_labels,
                    is_weakly_labeled, has_missing_labels
                )
            
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            # 更新进度条
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                **{k: f"{v.item() if hasattr(v, 'item') else v:.4f}" 
                   for k, v in loss_dict.items() if k != 'total_loss'}
            })
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        return {'train_loss': avg_loss}
    
    def evaluate(self, loader: DataLoader, split: str = "val") -> Dict[str, Any]:
        """评估模型"""
        self.model.eval()
        
        all_frame_preds = []
        all_frame_targets = []
        all_weak_preds = []
        all_weak_targets = []
        
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(loader, desc=f"Evaluating {split}"):
                features = batch['features'].to(self.device)
                framewise_labels = batch['framewise_labels'].to(self.device)
                weak_labels = batch['weak_labels'].to(self.device)
                is_weakly_labeled = batch['is_weakly_labeled'].to(self.device)
                has_missing_labels = batch['has_missing_labels'].to(self.device)
                
                # 前向传播
                frame_preds, weak_preds = self.model(features)
                
                # 计算损失
                if isinstance(self.criterion, SemiSupervisedLoss):
                    loss, loss_dict = self.criterion.sed_loss(
                        frame_preds, framewise_labels,
                        weak_preds, weak_labels,
                        is_weakly_labeled, has_missing_labels
                    )
                else:
                    loss, loss_dict = self.criterion(
                        frame_preds, framewise_labels,
                        weak_preds, weak_labels,
                        is_weakly_labeled, has_missing_labels
                    )
                
                total_loss += loss.item()
                num_batches += 1
                
                # 收集预测和目标
                all_frame_preds.append(torch.sigmoid(frame_preds).cpu().numpy())
                all_frame_targets.append(framewise_labels.cpu().numpy())
                all_weak_preds.append(torch.sigmoid(weak_preds).cpu().numpy())
                all_weak_targets.append(weak_labels.cpu().numpy())
        
        # 合并所有批次
        all_frame_preds = np.concatenate(all_frame_preds, axis=0)
        all_frame_targets = np.concatenate(all_frame_targets, axis=0)
        all_weak_preds = np.concatenate(all_weak_preds, axis=0)
        all_weak_targets = np.concatenate(all_weak_targets, axis=0)
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        
        results = {f'{split}_loss': avg_loss}
        
        # 计算指标
        if self.metrics:
            frame_metrics = self.metrics.compute_frame_metrics(
                all_frame_preds, all_frame_targets
            )
            weak_metrics = self.metrics.compute_weak_metrics(
                all_weak_preds, all_weak_targets
            )
            
            results[f'{split}_frame_f1'] = frame_metrics['overall_f1']
            results[f'{split}_frame_precision'] = frame_metrics['overall_precision']
            results[f'{split}_frame_recall'] = frame_metrics['overall_recall']
            results[f'{split}_weak_f1'] = weak_metrics['overall_f1']
            
            # 存储详细指标
            results[f'{split}_frame_metrics'] = frame_metrics
            results[f'{split}_weak_metrics'] = weak_metrics
        
        return results
    
    def train(self) -> Dict[str, Any]:
        """训练模型"""
        print(f"Starting training for {self.epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters())}")
        
        for epoch in range(self.epochs):
            # 训练
            train_results = self.train_epoch(epoch)
            
            # 验证
            if self.val_loader:
                val_results = self.evaluate(self.val_loader, split="val")
                
                # 合并结果
                epoch_results = {**train_results, **val_results, 'epoch': epoch + 1}
                
                # 检查是否是最佳模型
                val_f1 = val_results.get('val_frame_f1', 0.0)
                
                if val_f1 > self.best_val_f1:
                    self.best_val_f1 = val_f1
                    self.patience_counter = 0
                    self.save_checkpoint(epoch, is_best=True)
                    print(f"New best model! Val F1: {val_f1:.4f}")
                else:
                    self.patience_counter += 1
                    print(f"Val F1: {val_f1:.4f} (Best: {self.best_val_f1:.4f})")
                
                # 更新学习率调度器
                self.scheduler.step(val_f1)
                
                # 早停检查
                if self.patience_counter >= self.early_stopping_patience:
                    print(f"Early stopping triggered after {epoch + 1} epochs")
                    break
            else:
                epoch_results = {**train_results, 'epoch': epoch + 1}
                # 如果没有验证集，每个epoch都保存
                self.save_checkpoint(epoch, is_best=True)
            
            self.training_history.append(epoch_results)
        
        # 测试
        if self.test_loader:
            print("\nTesting best model...")
            self.load_checkpoint(is_best=True)
            test_results = self.evaluate(self.test_loader, split="test")
            print(f"Test Results: {test_results}")
        
        # 保存训练历史
        history_path = os.path.join(self.save_dir, 'training_history.json')
        with open(history_path, 'w', encoding='utf-8') as f:
            json.dump(self.training_history, f, indent=2, default=str)
        
        return {
            'best_val_f1': self.best_val_f1,
            'training_history': self.training_history
        }
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_f1': self.best_val_f1,
            'event_classes': self.event_classes
        }
        
        if self.mean_teacher:
            checkpoint['teacher_state_dict'] = self.mean_teacher.teacher.state_dict()
        
        # 保存最新检查点
        latest_path = os.path.join(self.save_dir, 'checkpoint_latest.pt')
        torch.save(checkpoint, latest_path)
        
        # 保存最佳检查点
        if is_best:
            best_path = os.path.join(self.save_dir, 'checkpoint_best.pt')
            torch.save(checkpoint, best_path)
    
    def load_checkpoint(self, is_best: bool = True, checkpoint_path: Optional[str] = None):
        """加载检查点"""
        if checkpoint_path is None:
            if is_best:
                checkpoint_path = os.path.join(self.save_dir, 'checkpoint_best.pt')
            else:
                checkpoint_path = os.path.join(self.save_dir, 'checkpoint_latest.pt')
        
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.best_val_f1 = checkpoint.get('best_val_f1', 0.0)
        self.event_classes = checkpoint.get('event_classes', [])
        
        if self.mean_teacher and 'teacher_state_dict' in checkpoint:
            self.mean_teacher.teacher.load_state_dict(checkpoint['teacher_state_dict'])
        
        print(f"Loaded checkpoint from {checkpoint_path}")
        print(f"Event classes: {self.event_classes}")


def predict(
    model: SEDModel,
    features: torch.Tensor,
    device: str = "cpu",
    threshold: float = 0.5
) -> Dict[str, Any]:
    """
    进行预测
    Args:
        model: 模型
        features: 特征张量
        device: 设备
        threshold: 分类阈值
    
    Returns:
        predictions: 预测结果
    """
    model.eval()
    device = torch.device(device)
    model = model.to(device)
    features = features.to(device)
    
    with torch.no_grad():
        frame_preds, weak_preds = model(features)
        
        # 转换为概率
        frame_probs = torch.sigmoid(frame_preds).cpu().numpy()
        weak_probs = torch.sigmoid(weak_preds).cpu().numpy()
        
        # 应用阈值
        frame_preds_binary = (frame_probs > threshold).astype(int)
        weak_preds_binary = (weak_probs > threshold).astype(int)
    
    return {
        'frame_probs': frame_probs,
        'weak_probs': weak_probs,
        'frame_predictions': frame_preds_binary,
        'weak_predictions': weak_preds_binary,
        'threshold': threshold
    }
