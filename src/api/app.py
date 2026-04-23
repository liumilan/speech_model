import os
import sys
import tempfile
import torch
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
import json
import uuid
from datetime import datetime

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

# 全局模型实例
model = None
event_classes = []
model_loaded = False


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
                if isinstance(m, torch.nn.Conv2d) or isinstance(m, torch.nn.Linear):
                    torch.nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        torch.nn.init.zeros_(m.bias)
            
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
        
        result = {
            'file_path': file_path,
            'duration': round(duration, 3),
            'sample_rate': SAMPLE_RATE,
            'event_classes': event_classes,
            'threshold': THRESHOLD,
            'weak_predictions': weak_predictions,
            'events': merged_events,
            'num_events': len(merged_events)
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


# API路由
@app.route('/api/health', methods=['GET'])
def health_check():
    """健康检查"""
    return jsonify({
        'status': 'ok',
        'timestamp': datetime.now().isoformat(),
        'model_loaded': model_loaded,
        'event_classes': event_classes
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
        'threshold': THRESHOLD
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
                'GET /api/event-classes': 'Get event classes'
            }
        })


# 静态文件服务
@app.route('/<path:path>')
def static_file(path):
    """服务前端静态文件"""
    frontend_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'frontend')
    return send_from_directory(frontend_dir, path)


def run_server(host: str = '0.0.0.0', port: int = 5000, debug: bool = False):
    """运行服务器"""
    # 预加载模型
    load_model()
    
    print(f"Starting server on http://{host}:{port}")
    app.run(host=host, port=port, debug=debug)


if __name__ == '__main__':
    run_server(debug=True)
