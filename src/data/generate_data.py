import numpy as np
import os
import json
from typing import List, Dict, Tuple, Optional
import random
from scipy import signal
from scipy.io import wavfile


# 事件类别定义
EVENT_CLASSES = [
    'speech', 'music', 'dog_bark', 'cat_meow',
    'car_horn', 'door_knock', 'alarm', 'phone_ring',
    'footsteps', 'laughter', 'cough', 'sneeze',
    'water_tap', 'dishwasher', 'washing_machine', 'vacuum_cleaner'
]


def generate_sine_wave(
    frequency: float,
    duration: float,
    sample_rate: int = 16000,
    amplitude: float = 0.8
) -> np.ndarray:
    """
    生成正弦波
    Args:
        frequency: 频率 (Hz)
        duration: 时长 (秒)
        sample_rate: 采样率
        amplitude: 振幅
    
    Returns:
        音频波形
    """
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    wave = amplitude * np.sin(2 * np.pi * frequency * t)
    return wave


def generate_chord(
    frequencies: List[float],
    duration: float,
    sample_rate: int = 16000,
    amplitude: float = 0.6
) -> np.ndarray:
    """
    生成和弦（多个正弦波叠加）
    """
    wave = np.zeros(int(sample_rate * duration))
    for freq in frequencies:
        wave += generate_sine_wave(freq, duration, sample_rate, amplitude / len(frequencies))
    return wave


def generate_noise(
    duration: float,
    sample_rate: int = 16000,
    amplitude: float = 0.3,
    noise_type: str = 'white'
) -> np.ndarray:
    """
    生成噪声
    Args:
        duration: 时长 (秒)
        sample_rate: 采样率
        amplitude: 振幅
        noise_type: 噪声类型 ('white', 'pink', 'brown')
    
    Returns:
        噪声波形
    """
    n_samples = int(sample_rate * duration)
    
    if noise_type == 'white':
        noise = np.random.randn(n_samples)
    elif noise_type == 'pink':
        # 粉红噪声（1/f噪声）
        white = np.random.randn(n_samples)
        # 使用FFT生成粉红噪声
        fft = np.fft.rfft(white)
        freq = np.fft.rfftfreq(n_samples, 1/sample_rate)
        # 避免除零
        freq[0] = freq[1] if len(freq) > 1 else 1
        fft = fft / np.sqrt(freq)
        noise = np.fft.irfft(fft, n_samples)
    elif noise_type == 'brown':
        # 布朗噪声（1/f²噪声）
        white = np.random.randn(n_samples)
        noise = np.cumsum(white)
        # 归一化
        noise = (noise - np.mean(noise)) / np.std(noise)
    else:
        noise = np.random.randn(n_samples)
    
    return amplitude * noise


def generate_pulse(
    duration: float,
    sample_rate: int = 16000,
    amplitude: float = 0.9,
    pulse_frequency: float = 10.0,
    pulse_width: float = 0.1
) -> np.ndarray:
    """
    生成脉冲序列
    Args:
        duration: 总时长
        sample_rate: 采样率
        amplitude: 振幅
        pulse_frequency: 脉冲频率（每秒脉冲数）
        pulse_width: 脉冲宽度比例
    
    Returns:
        脉冲波形
    """
    n_samples = int(sample_rate * duration)
    wave = np.zeros(n_samples)
    
    pulse_period = int(sample_rate / pulse_frequency)
    pulse_samples = int(pulse_period * pulse_width)
    
    for i in range(0, n_samples, pulse_period):
        if i + pulse_samples <= n_samples:
            # 使用高斯包络的脉冲
            t = np.linspace(-1, 1, pulse_samples)
            envelope = np.exp(-(t ** 2) * 10)
            wave[i:i + pulse_samples] = amplitude * envelope
    
    return wave


def generate_sweep(
    start_freq: float,
    end_freq: float,
    duration: float,
    sample_rate: int = 16000,
    amplitude: float = 0.7
) -> np.ndarray:
    """
    生成扫频信号
    Args:
        start_freq: 起始频率
        end_freq: 结束频率
        duration: 时长
        sample_rate: 采样率
        amplitude: 振幅
    
    Returns:
        扫频波形
    """
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    # 线性扫频
    phase = 2 * np.pi * (start_freq * t + (end_freq - start_freq) * t ** 2 / (2 * duration))
    wave = amplitude * np.sin(phase)
    return wave


def generate_speech_like(
    duration: float,
    sample_rate: int = 16000,
    amplitude: float = 0.6
) -> np.ndarray:
    """
    生成类语音信号（使用变化的基频和谐波）
    """
    n_samples = int(sample_rate * duration)
    wave = np.zeros(n_samples)
    
    # 模拟语音的动态变化
    t = np.linspace(0, duration, n_samples, endpoint=False)
    
    # 变化的基频（模拟语调变化）
    f0_mean = 150  # 平均基频
    f0_variation = 30  # 变化范围
    f0 = f0_mean + f0_variation * np.sin(2 * np.pi * 2 * t)  # 2Hz的变化
    
    # 生成带谐波的信号
    for i in range(n_samples):
        # 当前基频
        current_f0 = f0[i]
        # 时间位置
        current_t = t[i]
        
        # 生成多个谐波
        sample = 0
        for harmonic in range(1, 6):
            freq = current_f0 * harmonic
            # 振幅随谐波次数衰减
            harm_amp = amplitude / harmonic
            sample += harm_amp * np.sin(2 * np.pi * freq * current_t)
        
        # 添加抖动（模拟不完美的声带振动）
        jitter = np.random.randn() * 0.05
        sample *= (1 + jitter)
        
        wave[i] = sample
    
    # 应用振幅包络（模拟停顿和重音）
    envelope = np.ones(n_samples)
    # 随机添加一些停顿
    n_pauses = random.randint(1, 3)
    for _ in range(n_pauses):
        pause_start = random.randint(0, n_samples - int(sample_rate * 0.2))
        pause_duration = int(sample_rate * random.uniform(0.1, 0.3))
        envelope[pause_start:pause_start + pause_duration] *= 0.1
    
    # 添加重音
    n_stresses = random.randint(2, 5)
    for _ in range(n_stresses):
        stress_start = random.randint(0, n_samples - int(sample_rate * 0.3))
        stress_duration = int(sample_rate * random.uniform(0.1, 0.3))
        stress_env = np.hamming(stress_duration) * 0.5 + 1.0
        envelope[stress_start:stress_start + stress_duration] *= stress_env
    
    wave = wave * envelope
    
    return wave


def generate_music_like(
    duration: float,
    sample_rate: int = 16000,
    amplitude: float = 0.5
) -> np.ndarray:
    """
    生成类音乐信号（使用和弦和节奏）
    """
    n_samples = int(sample_rate * duration)
    wave = np.zeros(n_samples)
    
    # 简单的和弦进行
    chord_progression = [
        [261.63, 329.63, 392.00],  # C大调和弦
        [293.66, 369.99, 440.00],  # D小调和弦
        [349.23, 440.00, 523.25],  # F大调和弦
        [392.00, 493.88, 587.33],  # G大调和弦
    ]
    
    # 每个和弦持续的时间
    chord_duration = 2.0  # 秒
    chord_samples = int(chord_duration * sample_rate)
    
    # 节奏模式
    rhythm_pattern = [1.0, 0.7, 0.8, 0.7]  # 强-弱-次强-弱
    
    for chord_idx, chord in enumerate(chord_progression):
        start_sample = chord_idx * chord_samples
        if start_sample >= n_samples:
            break
        
        end_sample = min(start_sample + chord_samples, n_samples)
        actual_samples = end_sample - start_sample
        
        # 生成和弦
        chord_wave = generate_chord(chord, actual_samples / sample_rate, sample_rate, amplitude)
        
        # 应用节奏包络
        beat_duration = int(sample_rate * 0.5)  # 每拍0.5秒
        envelope = np.zeros(actual_samples)
        
        for beat in range(actual_samples // beat_duration + 1):
            beat_start = beat * beat_duration
            beat_end = min(beat_start + beat_duration, actual_samples)
            beat_samples = beat_end - beat_start
            
            # 节奏强度
            rhythm_idx = beat % len(rhythm_pattern)
            intensity = rhythm_pattern[rhythm_idx]
            
            # 攻击和衰减包络
            attack = int(beat_samples * 0.1)
            decay = int(beat_samples * 0.3)
            sustain = beat_samples - attack - decay
            
            beat_env = np.concatenate([
                np.linspace(0, intensity, attack),
                np.linspace(intensity, intensity * 0.7, decay),
                np.linspace(intensity * 0.7, 0, sustain) if sustain > 0 else []
            ])
            
            # 确保长度匹配
            if len(beat_env) < beat_samples:
                beat_env = np.pad(beat_env, (0, beat_samples - len(beat_env)))
            
            envelope[beat_start:beat_end] = beat_env[:beat_samples]
        
        # 应用包络
        chord_wave = chord_wave * envelope
        
        # 添加到主波形
        wave[start_sample:end_sample] = chord_wave
    
    return wave


# 事件生成器映射
EVENT_GENERATORS = {
    'speech': generate_speech_like,
    'music': generate_music_like,
    'dog_bark': lambda d, sr, a: generate_sweep(200, 800, d, sr, a),
    'cat_meow': lambda d, sr, a: generate_sweep(400, 1000, d, sr, a * 0.8),
    'car_horn': lambda d, sr, a: generate_pulse(d, sr, a, 2.0, 0.3),
    'door_knock': lambda d, sr, a: generate_pulse(d, sr, a, 1.0, 0.2),
    'alarm': lambda d, sr, a: generate_sweep(800, 2000, d, sr, a),
    'phone_ring': lambda d, sr, a: generate_pulse(d, sr, a, 1.5, 0.4),
    'footsteps': lambda d, sr, a: generate_pulse(d, sr, a * 0.6, 2.0, 0.15),
    'laughter': lambda d, sr, a: generate_pulse(d, sr, a * 0.7, 5.0, 0.2),
    'cough': lambda d, sr, a: generate_noise(d, sr, a * 0.8, 'brown'),
    'sneeze': lambda d, sr, a: generate_noise(d, sr, a, 'white') * np.exp(-np.linspace(0, 5, int(sr * d))),
    'water_tap': lambda d, sr, a: generate_noise(d, sr, a * 0.5, 'pink'),
    'dishwasher': lambda d, sr, a: generate_noise(d, sr, a * 0.4, 'white') + generate_sine_wave(100, d, sr, a * 0.2),
    'washing_machine': lambda d, sr, a: generate_noise(d, sr, a * 0.5, 'pink') + generate_sine_wave(50, d, sr, a * 0.3),
    'vacuum_cleaner': lambda d, sr, a: generate_noise(d, sr, a * 0.6, 'white')
}


def generate_event(
    event_type: str,
    duration: float,
    sample_rate: int = 16000,
    amplitude: float = 0.7
) -> np.ndarray:
    """
    生成指定类型的声音事件
    """
    if event_type in EVENT_GENERATORS:
        return EVENT_GENERATORS[event_type](duration, sample_rate, amplitude)
    else:
        # 默认生成噪声
        return generate_noise(duration, sample_rate, amplitude)


def generate_audio_sample(
    sample_duration: float = 10.0,
    sample_rate: int = 16000,
    max_events: int = 5,
    allow_overlap: bool = True,
    is_weakly_labeled: bool = False,
    has_missing_labels: bool = False
) -> Tuple[np.ndarray, List[Dict], bool, bool]:
    """
    生成一个完整的音频样本，包含多个事件
    Args:
        sample_duration: 样本总时长
        sample_rate: 采样率
        max_events: 最大事件数
        allow_overlap: 是否允许事件重叠
        is_weakly_labeled: 是否为弱标签（只标注存在哪些事件，不标注时间）
        has_missing_labels: 是否有缺失标签（部分事件未标注）
    
    Returns:
        audio: 音频波形
        events: 事件列表
        is_weakly_labeled: 是否为弱标签
        has_missing_labels: 是否有缺失标签
    """
    n_samples = int(sample_duration * sample_rate)
    audio = np.zeros(n_samples)
    
    # 生成背景噪声
    background = generate_noise(sample_duration, sample_rate, 0.15, 'pink')
    audio += background
    
    # 确定要生成的事件数量
    n_events = random.randint(1, max_events)
    
    # 随机选择事件类型
    selected_events = random.sample(EVENT_CLASSES, min(n_events, len(EVENT_CLASSES)))
    
    events = []
    used_intervals = []
    
    for event_type in selected_events:
        # 随机事件时长（0.5秒到3秒）
        event_duration = random.uniform(0.5, min(3.0, sample_duration * 0.5))
        
        # 确定事件开始时间
        if allow_overlap:
            # 允许重叠，随机选择开始时间
            start_time = random.uniform(0, sample_duration - event_duration)
        else:
            # 不允许重叠，找到空闲区间
            start_time = None
            # 尝试最多100次找到合适的位置
            for _ in range(100):
                candidate_start = random.uniform(0, sample_duration - event_duration)
                candidate_end = candidate_start + event_duration
                
                # 检查是否与已有事件重叠
                overlap = False
                for used_start, used_end in used_intervals:
                    if not (candidate_end <= used_start or candidate_start >= used_end):
                        overlap = True
                        break
                
                if not overlap:
                    start_time = candidate_start
                    break
            
            if start_time is None:
                # 如果找不到位置，跳过这个事件
                continue
        
        end_time = start_time + event_duration
        used_intervals.append((start_time, end_time))
        
        # 生成事件音频
        amplitude = random.uniform(0.4, 0.8)
        event_audio = generate_event(event_type, event_duration, sample_rate, amplitude)
        
        # 添加淡入淡出
        fade_samples = int(sample_rate * 0.1)
        if len(event_audio) > 2 * fade_samples:
            fade_in = np.linspace(0, 1, fade_samples)
            fade_out = np.linspace(1, 0, fade_samples)
            event_audio[:fade_samples] *= fade_in
            event_audio[-fade_samples:] *= fade_out
        
        # 将事件添加到音频中
        start_sample = int(start_time * sample_rate)
        end_sample = start_sample + len(event_audio)
        
        if end_sample <= n_samples:
            audio[start_sample:end_sample] += event_audio
        
        # 决定是否标注此事件（对于缺失标签情况）
        if has_missing_labels and random.random() < 0.3:
            # 30%的概率不标注此事件
            continue
        
        events.append({
            'label': event_type,
            'start_time': start_time,
            'end_time': end_time
        })
    
    # 归一化音频
    if np.max(np.abs(audio)) > 0:
        audio = audio / np.max(np.abs(audio)) * 0.9
    
    return audio, events, is_weakly_labeled, has_missing_labels


def generate_dataset(
    output_dir: str,
    n_samples: int = 50,
    sample_duration: float = 10.0,
    sample_rate: int = 16000,
    split_ratio: Tuple[float, float, float] = (0.7, 0.15, 0.15)
):
    """
    生成完整的数据集
    Args:
        output_dir: 输出目录
        n_samples: 总样本数
        sample_duration: 每个样本的时长
        sample_rate: 采样率
        split_ratio: 训练、验证、测试集比例
    """
    # 创建目录
    train_dir = os.path.join(output_dir, 'train')
    val_dir = os.path.join(output_dir, 'val')
    test_dir = os.path.join(output_dir, 'test')
    
    for d in [train_dir, val_dir, test_dir]:
        os.makedirs(d, exist_ok=True)
    
    # 计算各部分样本数
    train_count = int(n_samples * split_ratio[0])
    val_count = int(n_samples * split_ratio[1])
    test_count = n_samples - train_count - val_count
    
    # 生成训练集（包含弱标签和缺失标签）
    train_annotations = {}
    for i in range(train_count):
        # 随机决定是否为弱标签或缺失标签
        is_weakly = random.random() < 0.3  # 30%弱标签
        has_missing = random.random() < 0.4  # 40%有缺失标签
        
        audio, events, is_weak, has_mis = generate_audio_sample(
            sample_duration=sample_duration,
            sample_rate=sample_rate,
            max_events=5,
            allow_overlap=True,
            is_weakly_labeled=is_weakly,
            has_missing_labels=has_missing
        )
        
        filename = f'train_{i:04d}.wav'
        file_path = os.path.join(train_dir, filename)
        
        # 保存音频
        wavfile.write(file_path, sample_rate, (audio * 32767).astype(np.int16))
        
        # 保存标注
        train_annotations[filename] = {
            'duration': sample_duration,
            'events': events,
            'is_weakly_labeled': is_weak,
            'has_missing_labels': has_mis
        }
    
    # 生成验证集（强标签，无缺失）
    val_annotations = {}
    for i in range(val_count):
        audio, events, _, _ = generate_audio_sample(
            sample_duration=sample_duration,
            sample_rate=sample_rate,
            max_events=4,
            allow_overlap=True,
            is_weakly_labeled=False,
            has_missing_labels=False
        )
        
        filename = f'val_{i:04d}.wav'
        file_path = os.path.join(val_dir, filename)
        
        wavfile.write(file_path, sample_rate, (audio * 32767).astype(np.int16))
        
        val_annotations[filename] = {
            'duration': sample_duration,
            'events': events,
            'is_weakly_labeled': False,
            'has_missing_labels': False
        }
    
    # 生成测试集（强标签，无缺失）
    test_annotations = {}
    for i in range(test_count):
        audio, events, _, _ = generate_audio_sample(
            sample_duration=sample_duration,
            sample_rate=sample_rate,
            max_events=5,
            allow_overlap=True,
            is_weakly_labeled=False,
            has_missing_labels=False
        )
        
        filename = f'test_{i:04d}.wav'
        file_path = os.path.join(test_dir, filename)
        
        wavfile.write(file_path, sample_rate, (audio * 32767).astype(np.int16))
        
        test_annotations[filename] = {
            'duration': sample_duration,
            'events': events,
            'is_weakly_labeled': False,
            'has_missing_labels': False
        }
    
    # 保存标注文件
    with open(os.path.join(train_dir, 'annotations.json'), 'w', encoding='utf-8') as f:
        json.dump(train_annotations, f, indent=2, ensure_ascii=False)
    
    with open(os.path.join(val_dir, 'annotations.json'), 'w', encoding='utf-8') as f:
        json.dump(val_annotations, f, indent=2, ensure_ascii=False)
    
    with open(os.path.join(test_dir, 'annotations.json'), 'w', encoding='utf-8') as f:
        json.dump(test_annotations, f, indent=2, ensure_ascii=False)
    
    # 保存事件类别
    with open(os.path.join(output_dir, 'event_classes.json'), 'w', encoding='utf-8') as f:
        json.dump(EVENT_CLASSES, f, indent=2, ensure_ascii=False)
    
    print(f"数据集生成完成！")
    print(f"训练集: {train_count} 个样本")
    print(f"验证集: {val_count} 个样本")
    print(f"测试集: {test_count} 个样本")
    print(f"事件类别: {EVENT_CLASSES}")
    print(f"输出目录: {output_dir}")


if __name__ == '__main__':
    # 设置随机种子
    random.seed(42)
    np.random.seed(42)
    
    # 生成数据集
    output_directory = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'data', 'synthetic'
    )
    
    generate_dataset(
        output_dir=output_directory,
        n_samples=100,  # 生成100个样本
        sample_duration=10.0,  # 每个样本10秒
        sample_rate=16000
    )
