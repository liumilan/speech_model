import os
import json
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from torch.utils.data import Dataset, DataLoader
import torch
from dataclasses import dataclass

from src.utils.audio_utils import (
    load_audio,
    extract_features,
    augment_audio,
    pad_audio,
    normalize_audio,
    time_to_frames
)


@dataclass
class Event:
    """声音事件数据类"""
    label: str
    start_time: float
    end_time: float


@dataclass
class AudioSample:
    """音频样本数据类"""
    file_path: str
    duration: float
    events: List[Event]
    is_weakly_labeled: bool = False
    has_missing_labels: bool = False


class SoundEventDataset(Dataset):
    """
    声音事件检测数据集类
    支持异构数据和缺失标签的半监督学习
    """
    
    def __init__(
        self,
        data_dir: str,
        annotations_file: Optional[str] = None,
        sample_rate: int = 16000,
        feature_type: str = "mel",
        n_mels: int = 64,
        n_fft: int = 2048,
        hop_length: int = 512,
        max_duration: float = 10.0,
        augment: bool = False,
        augment_prob: float = 0.5,
        event_classes: Optional[List[str]] = None,
        is_synthetic: bool = False
    ):
        """
        Args:
            data_dir: 音频文件目录
            annotations_file: 标注文件路径（JSON或CSV）
            sample_rate: 采样率
            feature_type: 特征类型 ('mel', 'mfcc', 'spectrogram')
            n_mels: 梅尔滤波器数量
            n_fft: FFT大小
            hop_length: 帧移
            max_duration: 最大音频时长（秒）
            augment: 是否进行数据增强
            augment_prob: 增强概率
            event_classes: 事件类别列表
            is_synthetic: 是否为合成数据
        """
        self.data_dir = data_dir
        self.annotations_file = annotations_file
        self.sample_rate = sample_rate
        self.feature_type = feature_type
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.max_duration = max_duration
        self.augment = augment
        self.augment_prob = augment_prob
        self.is_synthetic = is_synthetic
        
        # 计算最大样本数和帧数
        self.max_samples = int(max_duration * sample_rate)
        self.n_frames = int(np.ceil(self.max_samples / hop_length))
        
        # 加载音频文件列表
        self.audio_files = self._find_audio_files()
        
        # 加载标注
        self.annotations = self._load_annotations()
        
        # 设置事件类别
        if event_classes is None:
            self.event_classes = self._extract_event_classes()
        else:
            self.event_classes = event_classes
        
        self.n_classes = len(self.event_classes)
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.event_classes)}
    
    def _find_audio_files(self) -> List[str]:
        """查找目录中的所有音频文件"""
        audio_extensions = ['.wav', '.mp3', '.flac', '.ogg', '.m4a']
        audio_files = []
        
        for root, dirs, files in os.walk(self.data_dir):
            for file in files:
                if any(file.lower().endswith(ext) for ext in audio_extensions):
                    audio_files.append(os.path.join(root, file))
        
        return audio_files
    
    def _load_annotations(self) -> Dict[str, AudioSample]:
        """加载标注文件"""
        annotations = {}
        
        if self.annotations_file is None:
            # 如果没有标注文件，创建空标注
            for file_path in self.audio_files:
                filename = os.path.basename(file_path)
                annotations[filename] = AudioSample(
                    file_path=file_path,
                    duration=10.0,
                    events=[],
                    is_weakly_labeled=False,
                    has_missing_labels=True
                )
            return annotations
        
        # 读取标注文件
        if self.annotations_file.endswith('.json'):
            with open(self.annotations_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
        elif self.annotations_file.endswith('.csv'):
            df = pd.read_csv(self.annotations_file)
            # 将CSV转换为JSON格式
            data = self._csv_to_json(df)
        else:
            raise ValueError(f"Unsupported annotation file format: {self.annotations_file}")
        
        # 解析标注数据
        for filename, sample_data in data.items():
            file_path = os.path.join(self.data_dir, filename)
            
            events = []
            if 'events' in sample_data:
                for event_data in sample_data['events']:
                    event = Event(
                        label=event_data['label'],
                        start_time=event_data['start_time'],
                        end_time=event_data['end_time']
                    )
                    events.append(event)
            
            audio_sample = AudioSample(
                file_path=file_path,
                duration=sample_data.get('duration', 10.0),
                events=events,
                is_weakly_labeled=sample_data.get('is_weakly_labeled', False),
                has_missing_labels=sample_data.get('has_missing_labels', False)
            )
            
            annotations[filename] = audio_sample
        
        return annotations
    
    def _csv_to_json(self, df: pd.DataFrame) -> Dict:
        """将CSV格式转换为JSON格式"""
        data = {}
        
        for _, row in df.iterrows():
            filename = row['filename']
            if filename not in data:
                data[filename] = {
                    'duration': row.get('duration', 10.0),
                    'events': [],
                    'is_weakly_labeled': row.get('is_weakly_labeled', False),
                    'has_missing_labels': row.get('has_missing_labels', False)
                }
            
            if 'label' in row and pd.notna(row['label']):
                event = {
                    'label': row['label'],
                    'start_time': row.get('start_time', 0.0),
                    'end_time': row.get('end_time', 10.0)
                }
                data[filename]['events'].append(event)
        
        return data
    
    def _extract_event_classes(self) -> List[str]:
        """从标注中提取所有事件类别"""
        classes = set()
        for sample in self.annotations.values():
            for event in sample.events:
                classes.add(event.label)
        
        if not classes:
            # 如果没有标注，使用默认类别
            classes = {
                'speech', 'music', 'dog_bark', 'cat_meow', 
                'car_horn', 'door_knock', 'alarm', 'phone_ring',
                'footsteps', 'laughter', 'cough', 'sneeze',
                'water_tap', 'dishwasher', 'washing_machine', 'vacuum_cleaner'
            }
        
        return sorted(list(classes))
    
    def _create_framewise_labels(self, sample: AudioSample) -> np.ndarray:
        """
        创建帧级标签
        Args:
            sample: 音频样本
        
        Returns:
            labels: 帧级标签矩阵 (n_frames, n_classes)
        """
        labels = np.zeros((self.n_frames, self.n_classes), dtype=np.float32)
        
        for event in sample.events:
            if event.label not in self.class_to_idx:
                continue
            
            class_idx = self.class_to_idx[event.label]
            
            # 将时间转换为帧索引
            start_frame = time_to_frames(np.array([event.start_time]), self.sample_rate, self.hop_length)[0]
            end_frame = time_to_frames(np.array([event.end_time]), self.sample_rate, self.hop_length)[0]
            
            # 限制在有效范围内
            start_frame = max(0, min(start_frame, self.n_frames - 1))
            end_frame = max(start_frame, min(end_frame, self.n_frames - 1))
            
            # 标记该事件在这些帧中存在
            labels[start_frame:end_frame + 1, class_idx] = 1.0
        
        return labels
    
    def _create_weak_labels(self, sample: AudioSample) -> np.ndarray:
        """
        创建弱标签（仅指示事件是否存在，不关心时间）
        Args:
            sample: 音频样本
        
        Returns:
            labels: 弱标签向量 (n_classes,)
        """
        labels = np.zeros(self.n_classes, dtype=np.float32)
        
        for event in sample.events:
            if event.label in self.class_to_idx:
                labels[self.class_to_idx[event.label]] = 1.0
        
        return labels
    
    def __len__(self) -> int:
        return len(self.audio_files)
    
    def __getitem__(self, idx: int) -> Dict:
        """
        获取数据集中的样本
        Args:
            idx: 样本索引
        
        Returns:
            sample: 包含特征、标签等信息的字典
        """
        file_path = self.audio_files[idx]
        filename = os.path.basename(file_path)
        
        # 加载音频
        audio, sr = load_audio(file_path, sr=self.sample_rate)
        
        # 归一化
        audio = normalize_audio(audio)
        
        # 填充或截断到固定长度
        audio = pad_audio(audio, self.max_samples)
        
        # 数据增强
        if self.augment and np.random.random() < self.augment_prob:
            augment_types = ['time_stretch', 'pitch_shift', 'noise', 'none']
            augment_type = np.random.choice(augment_types)
            audio = augment_audio(audio, self.sample_rate, augment_type)
        
        # 提取特征
        features = extract_features(
            audio,
            sr=self.sample_rate,
            feature_type=self.feature_type,
            n_mels=self.n_mels,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )
        
        # 转换为张量并添加通道维度
        features = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
        
        # 获取标注
        if filename in self.annotations:
            sample = self.annotations[filename]
            framewise_labels = self._create_framewise_labels(sample)
            weak_labels = self._create_weak_labels(sample)
            is_weakly_labeled = sample.is_weakly_labeled
            has_missing_labels = sample.has_missing_labels
        else:
            # 无标注数据（用于半监督学习）
            framewise_labels = np.zeros((self.n_frames, self.n_classes), dtype=np.float32)
            weak_labels = np.zeros(self.n_classes, dtype=np.float32)
            is_weakly_labeled = False
            has_missing_labels = True
        
        # 转换为张量
        framewise_labels = torch.tensor(framewise_labels, dtype=torch.float32)
        weak_labels = torch.tensor(weak_labels, dtype=torch.float32)
        
        return {
            'features': features,
            'framewise_labels': framewise_labels,
            'weak_labels': weak_labels,
            'file_path': file_path,
            'filename': filename,
            'is_weakly_labeled': is_weakly_labeled,
            'has_missing_labels': has_missing_labels
        }


class HeterogeneousDataset(Dataset):
    """
    异构数据集类
    用于同时处理多种不同类型的数据集（如DESED和MAESTRO Real）
    """
    
    def __init__(
        self,
        datasets: List[SoundEventDataset],
        weights: Optional[List[float]] = None
    ):
        """
        Args:
            datasets: 数据集列表
            weights: 各数据集的采样权重
        """
        self.datasets = datasets
        
        if weights is None:
            # 默认按数据集大小比例采样
            total_samples = sum(len(ds) for ds in datasets)
            self.weights = [len(ds) / total_samples for ds in datasets]
        else:
            # 归一化权重
            total_weight = sum(weights)
            self.weights = [w / total_weight for w in weights]
        
        # 累积样本计数（用于索引映射）
        self.cumulative_sizes = np.cumsum([len(ds) for ds in datasets])
    
    def __len__(self) -> int:
        return sum(len(ds) for ds in self.datasets)
    
    def __getitem__(self, idx: int) -> Dict:
        # 确定属于哪个数据集
        dataset_idx = np.searchsorted(self.cumulative_sizes, idx, side='right')
        
        # 计算在该数据集中的索引
        if dataset_idx == 0:
            sample_idx = idx
        else:
            sample_idx = idx - self.cumulative_sizes[dataset_idx - 1]
        
        # 获取样本
        sample = self.datasets[dataset_idx][sample_idx]
        
        # 添加数据集来源信息
        sample['dataset_idx'] = dataset_idx
        sample['dataset_weight'] = self.weights[dataset_idx]
        
        return sample


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 16,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = False
) -> DataLoader:
    """
    创建数据加载器
    Args:
        dataset: 数据集
        batch_size: 批次大小
        shuffle: 是否打乱
        num_workers: 工作进程数
        pin_memory: 是否固定内存
    
    Returns:
        dataloader: 数据加载器
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )
