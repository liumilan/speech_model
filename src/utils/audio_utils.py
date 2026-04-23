import librosa
import numpy as np
import soundfile as sf
from scipy import signal
from typing import Tuple, List, Optional
import torch
import torchaudio


def load_audio(file_path: str, sr: int = 16000, mono: bool = True) -> Tuple[np.ndarray, int]:
    """
    加载音频文件
    Args:
        file_path: 音频文件路径
        sr: 采样率
        mono: 是否转换为单声道
    
    Returns:
        audio: 音频数据
        sr: 采样率
    """
    audio, sr = librosa.load(file_path, sr=sr, mono=mono)
    return audio, sr


def save_audio(file_path: str, audio: np.ndarray, sr: int = 16000):
    """
    保存音频文件
    Args:
        file_path: 保存路径
        audio: 音频数据
        sr: 采样率
    """
    sf.write(file_path, audio, sr)


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """
    归一化音频信号到[-1, 1]范围
    Args:
        audio: 输入音频数据
    
    Returns:
        归一化后的音频数据
    """
    return audio / np.max(np.abs(audio)) if np.max(np.abs(audio)) > 0 else audio


def extract_mfcc(
    audio: np.ndarray, 
    sr: int = 16000, 
    n_mfcc: int = 13, 
    n_fft: int = 2048, 
    hop_length: int = 512
) -> np.ndarray:
    """
    提取MFCC特征
    Args:
        audio: 音频数据
        sr: 采样率
        n_mfcc: MFCC系数数量
        n_fft: FFT大小
        hop_length: 帧移
    
    Returns:
        mfcc_features: MFCC特征矩阵 (n_mfcc, n_frames)
    """
    mfcc = librosa.feature.mfcc(
        y=audio, 
        sr=sr, 
        n_mfcc=n_mfcc, 
        n_fft=n_fft, 
        hop_length=hop_length
    )
    return mfcc


def extract_mel_spectrogram(
    audio: np.ndarray,
    sr: int = 16000,
    n_mels: int = 64,
    n_fft: int = 2048,
    hop_length: int = 512,
    fmin: int = 0,
    fmax: int = 8000
) -> np.ndarray:
    """
    提取梅尔频谱图
    Args:
        audio: 音频数据
        sr: 采样率
        n_mels: 梅尔滤波器数量
        n_fft: FFT大小
        hop_length: 帧移
        fmin: 最小频率
        fmax: 最大频率
    
    Returns:
        mel_spectrogram: 梅尔频谱图 (n_mels, n_frames)
    """
    mel_spec = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
        fmin=fmin,
        fmax=fmax
    )
    # 转换为对数刻度
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    return mel_spec_db


def extract_features(
    audio: np.ndarray,
    sr: int = 16000,
    feature_type: str = "mel",
    **kwargs
) -> np.ndarray:
    """
    提取音频特征
    Args:
        audio: 音频数据
        sr: 采样率
        feature_type: 特征类型 ('mel', 'mfcc', 'spectrogram')
        **kwargs: 其他参数
    
    Returns:
        features: 特征矩阵
    """
    if feature_type == "mel":
        return extract_mel_spectrogram(audio, sr, **kwargs)
    elif feature_type == "mfcc":
        return extract_mfcc(audio, sr, **kwargs)
    elif feature_type == "spectrogram":
        # 提取普通频谱图
        D = librosa.stft(audio, n_fft=kwargs.get('n_fft', 2048), hop_length=kwargs.get('hop_length', 512))
        S = np.abs(D)
        return librosa.amplitude_to_db(S, ref=np.max)
    else:
        raise ValueError(f"Unknown feature type: {feature_type}")


def pad_audio(audio: np.ndarray, target_length: int, mode: str = "constant") -> np.ndarray:
    """
    填充音频到目标长度
    Args:
        audio: 输入音频
        target_length: 目标长度
        mode: 填充模式
    
    Returns:
        填充后的音频
    """
    if len(audio) >= target_length:
        return audio[:target_length]
    
    pad_length = target_length - len(audio)
    return np.pad(audio, (0, pad_length), mode=mode)


def split_audio(audio: np.ndarray, segment_length: int, hop_length: int) -> List[np.ndarray]:
    """
    将音频分割成多个片段
    Args:
        audio: 输入音频
        segment_length: 片段长度
        hop_length: 片段之间的跳跃
    
    Returns:
        音频片段列表
    """
    segments = []
    for i in range(0, len(audio) - segment_length + 1, hop_length):
        segments.append(audio[i:i + segment_length])
    return segments


def time_stretch(audio: np.ndarray, rate: float) -> np.ndarray:
    """
    时间拉伸（改变速度但不改变音高）
    Args:
        audio: 输入音频
        rate: 拉伸比率（>1加快，<1减慢）
    
    Returns:
        时间拉伸后的音频
    """
    return librosa.effects.time_stretch(y=audio, rate=rate)


def pitch_shift(audio: np.ndarray, sr: int, n_steps: int) -> np.ndarray:
    """
    音高变化
    Args:
        audio: 输入音频
        sr: 采样率
        n_steps: 半音步数（正数升高，负数降低）
    
    Returns:
        音高变化后的音频
    """
    return librosa.effects.pitch_shift(y=audio, sr=sr, n_steps=n_steps)


def add_noise(audio: np.ndarray, noise_level: float = 0.1) -> np.ndarray:
    """
    添加高斯噪声
    Args:
        audio: 输入音频
        noise_level: 噪声强度
    
    Returns:
        添加噪声后的音频
    """
    noise = np.random.randn(len(audio)) * noise_level
    return audio + noise


def augment_audio(audio: np.ndarray, sr: int, augment_type: str, **kwargs) -> np.ndarray:
    """
    音频数据增强
    Args:
        audio: 输入音频
        sr: 采样率
        augment_type: 增强类型 ('time_stretch', 'pitch_shift', 'noise', 'none')
        **kwargs: 其他参数
    
    Returns:
        增强后的音频
    """
    if augment_type == "time_stretch":
        rate = kwargs.get('rate', 1.2)
        return time_stretch(audio, rate)
    elif augment_type == "pitch_shift":
        n_steps = kwargs.get('n_steps', 2)
        return pitch_shift(audio, sr, n_steps)
    elif augment_type == "noise":
        noise_level = kwargs.get('noise_level', 0.1)
        return add_noise(audio, noise_level)
    elif augment_type == "none":
        return audio
    else:
        raise ValueError(f"Unknown augmentation type: {augment_type}")


def get_audio_duration(audio: np.ndarray, sr: int) -> float:
    """
    获取音频时长（秒）
    Args:
        audio: 音频数据
        sr: 采样率
    
    Returns:
        时长（秒）
    """
    return len(audio) / sr


def frames_to_time(frame_indices: np.ndarray, sr: int, hop_length: int) -> np.ndarray:
    """
    将帧索引转换为时间（秒）
    Args:
        frame_indices: 帧索引数组
        sr: 采样率
        hop_length: 帧移
    
    Returns:
        时间数组（秒）
    """
    return librosa.frames_to_time(frame_indices, sr=sr, hop_length=hop_length)


def time_to_frames(times: np.ndarray, sr: int, hop_length: int) -> np.ndarray:
    """
    将时间（秒）转换为帧索引
    Args:
        times: 时间数组（秒）
        sr: 采样率
        hop_length: 帧移
    
    Returns:
        帧索引数组
    """
    return librosa.time_to_frames(times, sr=sr, hop_length=hop_length)


def resample_audio(audio: np.ndarray, original_sr: int, target_sr: int) -> Tuple[np.ndarray, int]:
    """
    重新采样音频
    Args:
        audio: 输入音频
        original_sr: 原始采样率
        target_sr: 目标采样率
    
    Returns:
        resampled_audio: 重采样后的音频
        target_sr: 目标采样率
    """
    resampled = librosa.resample(audio, orig_sr=original_sr, target_sr=target_sr)
    return resampled, target_sr
