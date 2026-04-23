import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List


class ConvBlock(nn.Module):
    """卷积块 - 包含卷积、批归一化、激活和池化"""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Tuple[int, int] = (3, 3),
        stride: Tuple[int, int] = (1, 1),
        padding: Tuple[int, int] = (1, 1),
        pool_size: Optional[Tuple[int, int]] = (2, 2),
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        
        self.pool = nn.MaxPool2d(pool_size) if pool_size else nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.pool(x)
        return x


class RNNBlock(nn.Module):
    """RNN块 - 用于序列建模"""
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        bidirectional: bool = True,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.rnn = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=bidirectional,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.bidirectional = bidirectional
        self.hidden_size = hidden_size
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, n_frames, input_size)
        output, _ = self.rnn(x)
        return output


class SEDModel(nn.Module):
    """
    声音事件检测模型
    基于CRNN架构，适用于声音事件检测任务
    """
    
    def __init__(
        self,
        n_mels: int = 64,
        n_classes: int = 10,
        n_frames: int = 313,
        conv_channels: List[int] = [16, 32, 64, 128],
        rnn_hidden_size: int = 128,
        rnn_num_layers: int = 2,
        bidirectional: bool = True,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.n_mels = n_mels
        self.n_classes = n_classes
        self.n_frames = n_frames
        
        # 计算卷积后的特征维度
        # 假设每次池化都将频率维度减半
        n_pooling_layers = len([c for c in conv_channels if c > 0])
        reduced_mels = n_mels // (2 ** n_pooling_layers)
        
        # 卷积层
        self.conv_layers = nn.ModuleList()
        in_channels = 1  # 输入特征图的通道数
        
        for out_channels in conv_channels:
            self.conv_layers.append(
                ConvBlock(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    dropout=dropout
                )
            )
            in_channels = out_channels
        
        # RNN层
        rnn_input_size = in_channels * reduced_mels
        self.rnn = RNNBlock(
            input_size=rnn_input_size,
            hidden_size=rnn_hidden_size,
            num_layers=rnn_num_layers,
            bidirectional=bidirectional,
            dropout=dropout
        )
        
        # 全连接层 - 帧级分类
        rnn_output_size = rnn_hidden_size * 2 if bidirectional else rnn_hidden_size
        self.frame_classifier = nn.Sequential(
            nn.Linear(rnn_output_size, rnn_hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(rnn_hidden_size, n_classes)
        )
        
        # 弱标签分类器（用于音频级分类）
        self.weak_classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(rnn_output_size, rnn_hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(rnn_hidden_size, n_classes)
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        Args:
            x: 输入特征 (batch_size, 1, n_mels, n_frames) 或 (batch_size, 1, n_frames, n_mels)
        
        Returns:
            frame_preds: 帧级预测 (batch_size, n_frames, n_classes)
            weak_preds: 弱标签预测 (batch_size, n_classes)
        """
        batch_size = x.shape[0]
        
        # 确保维度顺序正确 (batch_size, channels, freq, time)
        if x.shape[2] != self.n_mels:
            # 转置频率和时间维度
            x = x.transpose(2, 3)
        
        # 卷积层
        for conv_layer in self.conv_layers:
            x = conv_layer(x)
        
        # 重塑以适配RNN
        # x shape: (batch_size, channels, freq_reduced, time)
        batch_size, channels, freq_reduced, time_steps = x.shape
        
        # 转换为 (batch_size, time_steps, channels * freq_reduced)
        x = x.permute(0, 3, 1, 2).contiguous()
        x = x.view(batch_size, time_steps, channels * freq_reduced)
        
        # RNN层
        rnn_output = self.rnn(x)
        
        # 帧级预测
        frame_preds = self.frame_classifier(rnn_output)
        
        # 弱标签预测（基于RNN输出的时间池化）
        # rnn_output shape: (batch_size, time_steps, rnn_output_size)
        # 转换为 (batch_size, rnn_output_size, time_steps) 以适应1D池化
        rnn_for_weak = rnn_output.permute(0, 2, 1)
        weak_preds = self.weak_classifier(rnn_for_weak)
        
        return frame_preds, weak_preds


class MeanTeacher(nn.Module):
    """
    Mean Teacher模型
    用于半监督学习，通过学生模型和教师模型的一致性约束进行训练
    """
    
    def __init__(
        self,
        student_model: SEDModel,
        teacher_model: SEDModel,
        alpha: float = 0.999
    ):
        super().__init__()
        
        self.student = student_model
        self.teacher = teacher_model
        self.alpha = alpha
        
        # 初始化教师模型参数为学生模型的副本
        self._update_teacher_parameters(initial=True)
    
    def _update_teacher_parameters(self, initial: bool = False):
        """更新教师模型参数（指数移动平均）"""
        alpha = 0.0 if initial else self.alpha
        
        for teacher_param, student_param in zip(
            self.teacher.parameters(), self.student.parameters()
        ):
            teacher_param.data.mul_(alpha).add_(student_param.data, alpha=1 - alpha)
    
    def forward(
        self,
        x_student: torch.Tensor,
        x_teacher: Optional[torch.Tensor] = None,
        update_teacher: bool = True
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
        """
        前向传播
        Args:
            x_student: 学生模型输入（可能带增强）
            x_teacher: 教师模型输入（无增强）
            update_teacher: 是否更新教师模型参数
        
        Returns:
            student_preds: 学生模型预测 (frame_preds, weak_preds)
            teacher_preds: 教师模型预测 (frame_preds, weak_preds)
        """
        # 学生模型前向传播
        student_frame_preds, student_weak_preds = self.student(x_student)
        
        # 教师模型前向传播（使用更干净的输入）
        if x_teacher is None:
            x_teacher = x_student
        
        with torch.no_grad():
            teacher_frame_preds, teacher_weak_preds = self.teacher(x_teacher)
        
        # 更新教师模型参数
        if update_teacher:
            self._update_teacher_parameters()
        
        return (
            (student_frame_preds, student_weak_preds),
            (teacher_frame_preds, teacher_weak_preds)
        )


def build_model(
    n_mels: int = 64,
    n_classes: int = 10,
    n_frames: int = 313,
    model_type: str = "crnn",
    **kwargs
) -> SEDModel:
    """
    构建模型
    Args:
        n_mels: 梅尔滤波器数量
        n_classes: 类别数量
        n_frames: 帧数
        model_type: 模型类型 ('crnn')
        **kwargs: 其他参数
    
    Returns:
        model: 模型实例
    """
    if model_type == "crnn":
        return SEDModel(
            n_mels=n_mels,
            n_classes=n_classes,
            n_frames=n_frames,
            **kwargs
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
