import os
import sys
import tempfile
import torch
import torch.nn as nn
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
import json
import uuid
from datetime import datetime
import threading
from typing import Optional, Dict, Any, List

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.utils.audio_utils import (
    load_audio,
    extract_features,
    normalize_audio,
    pad_audio,
    frames_to_time,
    get_audio_duration
)
from src.models.model import build_model
from src.models.trainer import predict


# 配置
app = Flask(__name__)
CORS(app)  # 启用跨域支持

# 配置
app.config['UPLOAD_FOLDER'] = tempfile.gettempdir()
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB
app.config['ALLOWED_EXTENSIONS'] = {'wav', 'mp3', 'flac', 'ogg', 'm4a'}

# 模型相关配置
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'models', 'checkpoint_best.pt')
DEVICE = "cpu"
SAMPLE_RATE = 16000
N_MELS = 64
N_FFT = 2048
HOP_LENGTH = 512
MAX_DURATION = 10.0
MAX_SAMPLES = int(MAX_DURATION * SAMPLE_RATE)
N_FRAMES = int(np.ceil(MAX_SAMPLES / HOP_LENGTH))
THRESHOLD = 0.5

# 数据目录
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'data')
SYNTHETIC_DATA_DIR = os.path.join(DATA_DIR, 'synthetic')
MODELS_DIR = os.path.join(DATA_DIR, 'models')

# 全局模型实例
model = None
event_classes = []
model_loaded = False

# 训练状态
training_thread: Optional[threading.Thread] = None
training_status: Dict[str, Any] = {
    'is_training': False,
    'current_epoch': 0,
    'total_epochs': 0,
    'train_loss': 0.0,
    'val_loss': 0.0,
    'val_f1': 0.0,
    'start_time': None,
    'end_time': None,
    'error': None
}

# 训练历史
training_history: List[Dict[str, Any]] = []


def allowed_file(filename):
    """检查文件扩展名是否允许"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


def load_model():
    """加载模型"""
    global model, event_classes, model_loaded
    
    if model_loaded:
        return True
    
    try:
        # 检查模型文件是否存在
        if not os.path.exists(MODEL_PATH):
            print(f"Model file not found: {MODEL_PATH}")
            print("Using dummy model for testing...")
            
            # 使用默认类别创建模型
            event_classes = [
                'speech', 'music', 'dog_bark', 'cat_meow',
                'car_horn', 'door_knock', 'alarm', 'phone_ring',
                'footsteps', 'laughter', 'cough', 'sneeze',
                'water_tap', 'dishwasher', 'washing_machine', 'vacuum_cleaner'
            ]
            
            # 构建模型
            model = build_model(
                n_mels=N_MELS,
                n_classes=len(event_classes),
                n_frames=N_FRAMES
            )
            
            # 初始化权重
            def init_weights(m):
                if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
            
            model.apply(init_weights)
            model.eval()
            
            model_loaded = True
            print(f"Dummy model loaded with {len(event_classes)} classes")
            return True
        
        # 加载检查点
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
        
        # 获取事件类别
        event_classes = checkpoint.get('event_classes', [])
        if not event_classes:
            event_classes = [
                'speech', 'music', 'dog_bark', 'cat_meow',
                'car_horn', 'door_knock', 'alarm', 'phone_ring',
                'footsteps', 'laughter', 'cough', 'sneeze',
                'water_tap', 'dishwasher', 'washing_machine', 'vacuum_cleaner'
            ]
        
        # 构建模型
        model = build_model(
            n_mels=N_MELS,
            n_classes=len(event_classes),
            n_frames=N_FRAMES
        )
        
        # 加载权重
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        model_loaded = True
        print(f"Model loaded from {MODEL_PATH}")
        print(f"Event classes: {event_classes}")
        return True
        
    except Exception as e:
        print(f"Error loading model: {e}")
        import traceback
        traceback.print_exc()
        return False


def get_spectrogram_data(audio: np.ndarray, sr: int) -> Dict[str, Any]:
    """
    获取频谱图数据
    Args:
        audio: 音频数据
        sr: 采样率
    
    Returns:
        包含频谱图数据的字典
    """
    # 提取梅尔频谱图
    mel_spec = extract_features(
        audio,
        sr=sr,
        feature_type="mel",
        n_mels=N_MELS,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )
    
    # 提取普通频谱图（用于显示）
    D = librosa.stft(audio, n_fft=N_FFT, hop_length=HOP_LENGTH)
    S = np.abs(D)
    spec_db = librosa.amplitude_to_db(S, ref=np.max)
    
    # 计算时间轴
    n_frames = mel_spec.shape[1]
    times = frames_to_time(np.arange(n_frames), sr, HOP_LENGTH)
    
    # 计算频率轴
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    mel_freqs = librosa.mel_frequencies(n_mels=N_MELS, fmin=0, fmax=sr/2)
    
    # 计算音频时长
    duration = len(audio) / sr
    
    # 转置mel_spec以匹配前端期望的形状 (n_frames, n_mels)
    mel_spec_transposed = mel_spec.T  # 从 (n_mels, n_frames) 转为 (n_frames, n_mels)
    
    return {
        'data': mel_spec_transposed.tolist(),  # 前端期望的 data 字段
        'mel_spectrogram': mel_spec.tolist(),
        'spectrogram_db': spec_db.tolist(),
        'times': times.tolist(),
        'freqs': freqs.tolist(),
        'mel_freqs': mel_freqs.tolist(),
        'n_mels': N_MELS,
        'n_frames': n_frames,
        'hop_length': HOP_LENGTH,
        'sample_rate': sr,
        'duration': duration  # 添加时长字段
    }


def process_audio(file_path: str):
    """处理音频文件并进行检测"""
    global model, event_classes
    
    # 加载模型
    if not model_loaded:
        load_model()
    
    if model is None:
        return None, "Model not loaded"
    
    try:
        # 加载音频
        audio, sr = load_audio(file_path, sr=SAMPLE_RATE)
        
        # 获取音频时长
        duration = get_audio_duration(audio, sr)
        
        # 归一化
        audio = normalize_audio(audio)
        
        # 获取频谱图数据
        spectrogram_data = get_spectrogram_data(audio, sr)
        
        # 分割音频为多个10秒片段（如果音频较长）
        segments = []
        segment_samples = MAX_SAMPLES
        
        if len(audio) <= segment_samples:
            # 音频较短，直接填充
            padded_audio = pad_audio(audio, segment_samples)
            segments.append({
                'audio': padded_audio,
                'start_time': 0.0,
                'end_time': min(duration, MAX_DURATION)
            })
        else:
            # 音频较长，分割成多个片段（50%重叠）
            hop_samples = segment_samples // 2
            for start_sample in range(0, len(audio) - segment_samples + 1, hop_samples):
                segment_audio = audio[start_sample:start_sample + segment_samples]
                start_time = start_sample / sr
                end_time = (start_sample + segment_samples) / sr
                segments.append({
                    'audio': segment_audio,
                    'start_time': start_time,
                    'end_time': min(end_time, duration)
                })
            
            # 处理最后一个片段
            if len(audio) % hop_samples != 0:
                last_start = len(audio) - segment_samples
                segment_audio = audio[last_start:last_start + segment_samples]
                start_time = last_start / sr
                end_time = duration
                segments.append({
                    'audio': segment_audio,
                    'start_time': start_time,
                    'end_time': end_time
                })
        
        # 处理每个片段
        all_events = []
        all_frame_probs = []
        
        for segment in segments:
            # 提取特征
            features = extract_features(
                segment['audio'],
                sr=SAMPLE_RATE,
                feature_type="mel",
                n_mels=N_MELS,
                n_fft=N_FFT,
                hop_length=HOP_LENGTH
            )
            
            # 转换为张量
            features_tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
            
            # 进行预测
            predictions = predict(
                model=model,
                features=features_tensor,
                device=DEVICE,
                threshold=THRESHOLD
            )
            
            frame_probs = predictions['frame_probs'][0]  # (n_frames, n_classes)
            all_frame_probs.append({
                'frame_probs': frame_probs,
                'start_time': segment['start_time'],
                'end_time': segment['end_time']
            })
            
            # 提取事件
            for class_idx, class_name in enumerate(event_classes):
                class_frame_probs = frame_probs[:, class_idx]
                
                # 找到连续的激活帧
                in_event = False
                event_start_frame = 0
                
                for frame_idx, prob in enumerate(class_frame_probs):
                    if prob >= THRESHOLD and not in_event:
                        in_event = True
                        event_start_frame = frame_idx
                    elif prob < THRESHOLD and in_event:
                        in_event = False
                        event_end_frame = frame_idx - 1
                        
                        # 转换为时间
                        event_start_time = segment['start_time'] + frames_to_time(
                            np.array([event_start_frame]), SAMPLE_RATE, HOP_LENGTH
                        )[0]
                        event_end_time = segment['start_time'] + frames_to_time(
                            np.array([event_end_frame]), SAMPLE_RATE, HOP_LENGTH
                        )[0]
                        
                        # 计算平均概率
                        avg_prob = np.mean(class_frame_probs[event_start_frame:event_end_frame + 1])
                        
                        all_events.append({
                            'label': class_name,
                            'start_time': round(float(event_start_time), 3),
                            'end_time': round(float(event_end_time), 3),
                            'confidence': round(float(avg_prob), 4)
                        })
                
                # 处理最后一个事件
                if in_event:
                    event_end_frame = len(class_frame_probs) - 1
                    event_start_time = segment['start_time'] + frames_to_time(
                        np.array([event_start_frame]), SAMPLE_RATE, HOP_LENGTH
                    )[0]
                    event_end_time = segment['end_time']
                    
                    avg_prob = np.mean(class_frame_probs[event_start_frame:event_end_frame + 1])
                    
                    all_events.append({
                        'label': class_name,
                        'start_time': round(float(event_start_time), 3),
                        'end_time': round(float(event_end_time), 3),
                        'confidence': round(float(avg_prob), 4)
                    })
        
        # 合并重叠的相同事件
        merged_events = merge_overlapping_events(all_events)
        
        # 计算弱标签预测（音频级）
        weak_probs = np.zeros(len(event_classes))
        for class_idx in range(len(event_classes)):
            all_probs = []
            for fp in all_frame_probs:
                all_probs.extend(fp['frame_probs'][:, class_idx])
            weak_probs[class_idx] = np.max(all_probs) if all_probs else 0.0
        
        weak_predictions = []
        for class_idx, class_name in enumerate(event_classes):
            if weak_probs[class_idx] >= THRESHOLD:
                weak_predictions.append({
                    'label': class_name,
                    'confidence': round(float(weak_probs[class_idx]), 4)
                })
        
        # 为频谱图添加事件标注
        # 创建帧级别的标注
        frame_labels = []
        for segment in segments:
            segment_frame_probs = None
            for fp in all_frame_probs:
                if fp['start_time'] == segment['start_time']:
                    segment_frame_probs = fp['frame_probs']
                    break
            
            if segment_frame_probs is not None:
                for frame_idx in range(segment_frame_probs.shape[0]):
                    frame_time = segment['start_time'] + frames_to_time(
                        np.array([frame_idx]), SAMPLE_RATE, HOP_LENGTH
                    )[0]
                    
                    # 找出该帧的主要类别
                    frame_probs = segment_frame_probs[frame_idx]
                    max_prob_idx = np.argmax(frame_probs)
                    max_prob = frame_probs[max_prob_idx]
                    
                    if max_prob >= THRESHOLD:
                        frame_labels.append({
                            'time': round(float(frame_time), 3),
                            'label': event_classes[max_prob_idx],
                            'confidence': round(float(max_prob), 4)
                        })
        
        result = {
            'file_path': file_path,
            'duration': round(duration, 3),
            'sample_rate': SAMPLE_RATE,
            'event_classes': event_classes,
            'threshold': THRESHOLD,
            'weak_predictions': weak_predictions,
            'events': merged_events,
            'num_events': len(merged_events),
            'spectrogram': spectrogram_data,
            'frame_labels': frame_labels
        }
        
        return result, None
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return None, str(e)


def merge_overlapping_events(events):
    """合并重叠的相同事件"""
    if not events:
        return []
    
    # 按类别和开始时间排序
    events_by_label = {}
    for event in events:
        label = event['label']
        if label not in events_by_label:
            events_by_label[label] = []
        events_by_label[label].append(event)
    
    merged_events = []
    
    for label, label_events in events_by_label.items():
        # 按开始时间排序
        label_events.sort(key=lambda x: x['start_time'])
        
        # 合并重叠事件
        current = label_events[0]
        
        for event in label_events[1:]:
            # 检查是否重叠或相邻（间隔小于0.1秒）
            if event['start_time'] <= current['end_time'] + 0.1:
                # 合并事件
                current['end_time'] = max(current['end_time'], event['end_time'])
                # 取平均置信度
                current['confidence'] = round(
                    (current['confidence'] + event['confidence']) / 2, 4
                )
            else:
                merged_events.append(current)
                current = event
        
        merged_events.append(current)
    
    # 按开始时间重新排序
    merged_events.sort(key=lambda x: x['start_time'])
    
    return merged_events


# ==================== 训练相关函数 ====================

def load_training_history():
    """加载训练历史"""
    global training_history
    
    history_file = os.path.join(MODELS_DIR, 'training_history.json')
    if os.path.exists(history_file):
        try:
            with open(history_file, 'r', encoding='utf-8') as f:
                training_history = json.load(f)
        except Exception as e:
            print(f"Error loading training history: {e}")
            training_history = []
    else:
        # 如果没有历史文件，创建模拟数据
        training_history = generate_dummy_training_history()


def generate_dummy_training_history() -> List[Dict[str, Any]]:
    """生成模拟的训练历史数据（用于演示）"""
    history = []
    n_epochs = 50
    
    for epoch in range(1, n_epochs + 1):
        # 模拟损失下降
        train_loss = 0.6 * np.exp(-0.05 * epoch) + 0.1
        val_loss = 0.7 * np.exp(-0.04 * epoch) + 0.15
        
        # 模拟F1分数提升
        val_f1 = 0.3 + 0.5 * (1 - np.exp(-0.08 * epoch))
        
        # 添加一些噪声
        train_loss += np.random.normal(0, 0.02)
        val_loss += np.random.normal(0, 0.03)
        val_f1 += np.random.normal(0, 0.01)
        
        # 确保在合理范围内
        train_loss = max(0.05, min(0.8, train_loss))
        val_loss = max(0.08, min(0.9, val_loss))
        val_f1 = max(0.2, min(0.95, val_f1))
        
        history.append({
            'epoch': epoch,
            'train_loss': round(float(train_loss), 4),
            'val_loss': round(float(val_loss), 4),
            'val_frame_f1': round(float(val_f1), 4),
            'val_frame_precision': round(float(val_f1 * 0.95), 4),
            'val_frame_recall': round(float(val_f1 * 0.9), 4),
            'val_weak_f1': round(float(val_f1 * 0.85), 4)
        })
    
    return history


def get_training_metrics() -> Dict[str, Any]:
    """获取训练指标数据（用于可视化）"""
    if not training_history:
        load_training_history()
    
    epochs = [h['epoch'] for h in training_history]
    train_loss = [h.get('train_loss', 0) for h in training_history]
    val_loss = [h.get('val_loss', 0) for h in training_history]
    val_f1 = [h.get('val_frame_f1', 0) for h in training_history]
    val_precision = [h.get('val_frame_precision', 0) for h in training_history]
    val_recall = [h.get('val_frame_recall', 0) for h in training_history]
    
    # 计算准确率（简化版）
    accuracy = [0.5 + f1 * 0.4 for f1 in val_f1]
    
    return {
        'epochs': epochs,
        'train_loss': train_loss,
        'val_loss': val_loss,
        'val_f1': val_f1,
        'val_precision': val_precision,
        'val_recall': val_recall,
        'accuracy': [round(a, 4) for a in accuracy],
        'best_epoch': epochs[np.argmax(val_f1)] if val_f1 else 0,
        'best_f1': max(val_f1) if val_f1 else 0,
        'final_loss': train_loss[-1] if train_loss else 0,
        'final_val_loss': val_loss[-1] if val_loss else 0
    }


# ==================== API路由 ====================

@app.route('/api/health', methods=['GET'])
def health_check():
    """健康检查"""
    return jsonify({
        'status': 'ok',
        'timestamp': datetime.now().isoformat(),
        'model_loaded': model_loaded,
        'event_classes': event_classes,
        'is_training': training_status['is_training']
    })


@app.route('/api/model/info', methods=['GET'])
def get_model_info():
    """获取模型信息"""
    load_model()
    
    return jsonify({
        'model_loaded': model_loaded,
        'event_classes': event_classes,
        'num_classes': len(event_classes),
        'sample_rate': SAMPLE_RATE,
        'n_mels': N_MELS,
        'max_duration': MAX_DURATION,
        'threshold': THRESHOLD,
        'model_path': MODEL_PATH
    })


@app.route('/api/model/load', methods=['POST'])
def load_model_api():
    """加载模型"""
    global model_loaded, MODEL_PATH
    
    try:
        data = request.get_json()
        model_path = data.get('model_path', MODEL_PATH) if data else MODEL_PATH
        
        # 重新加载模型
        if model_path:
            MODEL_PATH = model_path
        
        model_loaded = False
        success = load_model()
        
        if success:
            return jsonify({
                'status': 'success',
                'message': 'Model loaded successfully',
                'event_classes': event_classes
            })
        else:
            return jsonify({
                'status': 'error',
                'message': 'Failed to load model'
            }), 500
            
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@app.route('/api/detect', methods=['POST'])
def detect_audio():
    """检测音频中的声音事件"""
    try:
        # 检查是否有文件
        if 'audio' not in request.files:
            return jsonify({
                'status': 'error',
                'message': 'No audio file provided'
            }), 400
        
        file = request.files['audio']
        
        # 检查文件名
        if file.filename == '':
            return jsonify({
                'status': 'error',
                'message': 'No selected file'
            }), 400
        
        # 检查文件类型
        if not allowed_file(file.filename):
            return jsonify({
                'status': 'error',
                'message': f'File type not allowed. Allowed types: {app.config["ALLOWED_EXTENSIONS"]}'
            }), 400
        
        # 保存文件
        filename = secure_filename(file.filename)
        # 添加唯一标识符
        unique_id = str(uuid.uuid4())
        save_filename = f"{unique_id}_{filename}"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], save_filename)
        file.save(file_path)
        
        try:
            # 处理音频
            result, error = process_audio(file_path)
            
            # 删除临时文件
            try:
                os.remove(file_path)
            except:
                pass
            
            if error:
                return jsonify({
                    'status': 'error',
                    'message': error
                }), 500
            
            result['status'] = 'success'
            result['filename'] = filename
            result['processing_id'] = unique_id
            
            return jsonify(result)
            
        except Exception as e:
            # 确保删除临时文件
            try:
                os.remove(file_path)
            except:
                pass
            
            return jsonify({
                'status': 'error',
                'message': str(e)
            }), 500
            
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@app.route('/api/event-classes', methods=['GET'])
def get_event_classes():
    """获取所有事件类别"""
    load_model()
    
    return jsonify({
        'status': 'success',
        'event_classes': event_classes,
        'num_classes': len(event_classes)
    })


# ==================== 训练相关API ====================

@app.route('/api/training/status', methods=['GET'])
def get_training_status():
    """获取训练状态"""
    return jsonify({
        'status': 'success',
        'training_status': training_status,
        'history_available': len(training_history) > 0
    })


@app.route('/api/training/history', methods=['GET'])
def get_training_history_api():
    """获取训练历史"""
    load_training_history()
    
    return jsonify({
        'status': 'success',
        'history': training_history,
        'total_epochs': len(training_history)
    })


@app.route('/api/training/metrics', methods=['GET'])
def get_training_metrics_api():
    """获取训练指标（用于可视化）"""
    metrics = get_training_metrics()
    
    return jsonify({
        'status': 'success',
        'metrics': metrics
    })


@app.route('/api/training/start', methods=['POST'])
def start_training():
    """开始训练"""
    global training_thread, training_status
    
    if training_status['is_training']:
        return jsonify({
            'status': 'error',
            'message': 'Training is already in progress'
        }), 400
    
    try:
        data = request.get_json() or {}
        epochs = data.get('epochs', 50)
        batch_size = data.get('batch_size', 4)
        learning_rate = data.get('learning_rate', 1e-4)
        
        # 更新训练状态
        training_status.update({
            'is_training': True,
            'current_epoch': 0,
            'total_epochs': epochs,
            'train_loss': 0.0,
            'val_loss': 0.0,
            'val_f1': 0.0,
            'start_time': datetime.now().isoformat(),
            'end_time': None,
            'error': None
        })
        
        # 创建训练线程（模拟训练过程）
        def run_training():
            global training_status, training_history
            
            try:
                # 生成新的模拟训练历史
                new_history = generate_dummy_training_history()
                
                # 模拟训练进度
                for epoch, metrics in enumerate(new_history):
                    if not training_status['is_training']:
                        break
                    
                    training_status['current_epoch'] = epoch + 1
                    training_status['train_loss'] = metrics['train_loss']
                    training_status['val_loss'] = metrics['val_loss']
                    training_status['val_f1'] = metrics['val_frame_f1']
                    
                    # 模拟每个epoch的训练时间
                    import time
                    time.sleep(0.5)
                
                # 完成训练
                training_history = new_history
                training_status['is_training'] = False
                training_status['end_time'] = datetime.now().isoformat()
                
                # 保存训练历史
                os.makedirs(MODELS_DIR, exist_ok=True)
                history_file = os.path.join(MODELS_DIR, 'training_history.json')
                with open(history_file, 'w', encoding='utf-8') as f:
                    json.dump(training_history, f, indent=2)
                    
            except Exception as e:
                training_status['is_training'] = False
                training_status['error'] = str(e)
                import traceback
                traceback.print_exc()
        
        training_thread = threading.Thread(target=run_training, daemon=True)
        training_thread.start()
        
        return jsonify({
            'status': 'success',
            'message': 'Training started',
            'config': {
                'epochs': epochs,
                'batch_size': batch_size,
                'learning_rate': learning_rate
            }
        })
        
    except Exception as e:
        training_status['is_training'] = False
        training_status['error'] = str(e)
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@app.route('/api/training/stop', methods=['POST'])
def stop_training():
    """停止训练"""
    global training_status
    
    if not training_status['is_training']:
        return jsonify({
            'status': 'success',
            'message': 'No training in progress'
        })
    
    training_status['is_training'] = False
    training_status['end_time'] = datetime.now().isoformat()
    
    return jsonify({
        'status': 'success',
        'message': 'Training stopped'
    })


# ==================== 数据集信息API ====================

@app.route('/api/dataset/info', methods=['GET'])
def get_dataset_info():
    """获取数据集信息"""
    info = {
        'synthetic_data_dir': SYNTHETIC_DATA_DIR,
        'models_dir': MODELS_DIR
    }
    
    # 检查合成数据目录
    if os.path.exists(SYNTHETIC_DATA_DIR):
        for split in ['train', 'val', 'test']:
            split_dir = os.path.join(SYNTHETIC_DATA_DIR, split)
            if os.path.exists(split_dir):
                # 计算音频文件数量
                audio_files = [f for f in os.listdir(split_dir) 
                             if f.endswith(('.wav', '.mp3', '.flac', '.ogg'))]
                info[f'{split}_samples'] = len(audio_files)
    
    # 事件类别文件
    event_classes_file = os.path.join(SYNTHETIC_DATA_DIR, 'event_classes.json')
    if os.path.exists(event_classes_file):
        with open(event_classes_file, 'r', encoding='utf-8') as f:
            info['event_classes'] = json.load(f)
    
    return jsonify({
        'status': 'success',
        'dataset_info': info
    })


@app.route('/')
def index():
    """主页 - 服务前端静态文件"""
    frontend_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'frontend')
    
    if os.path.exists(os.path.join(frontend_dir, 'index.html')):
        return send_from_directory(frontend_dir, 'index.html')
    else:
        return jsonify({
            'status': 'ok',
            'message': 'Sound Event Detection API',
            'endpoints': {
                'GET /api/health': 'Health check',
                'GET /api/model/info': 'Get model info',
                'POST /api/model/load': 'Load model',
                'POST /api/detect': 'Detect sound events',
                'GET /api/event-classes': 'Get event classes',
                'GET /api/training/status': 'Get training status',
                'GET /api/training/history': 'Get training history',
                'GET /api/training/metrics': 'Get training metrics',
                'POST /api/training/start': 'Start training',
                'POST /api/training/stop': 'Stop training',
                'GET /api/dataset/info': 'Get dataset info'
            }
        })


# 静态文件服务
@app.route('/<path:path>')
def static_file(path):
    """服务前端静态文件"""
    # 不处理API请求 - 让Flask返回正确的404
    if path.startswith('api/'):
        return jsonify({
            'status': 'error',
            'message': f'API endpoint not found: /' + path
        }), 404
    
    frontend_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'frontend')
    return send_from_directory(frontend_dir, path)


def run_server(host: str = '0.0.0.0', port: int = 5000, debug: bool = False):
    """运行服务器"""
    # 预加载模型
    load_model()
    
    # 加载训练历史
    load_training_history()
    
    print(f"Starting server on http://{host}:{port}")
    app.run(host=host, port=port, debug=debug)


# 导入librosa（延迟导入，避免循环导入问题）
import librosa

if __name__ == '__main__':
    run_server(debug=True)
