// 全局配置
const API_BASE_URL = window.location.origin;

// 事件类别颜色映射
const EVENT_COLORS = [
    '#6366f1', '#10b981', '#f59e0b', '#ef4444',
    '#8b5cf6', '#06b6d4', '#ec4899', '#84cc16',
    '#f97316', '#14b8a6', '#a855f7', '#22c55e',
    '#eab308', '#0ea5e9', '#f43f5e', '#78716c'
];

// DOM元素
const uploadArea = document.getElementById('uploadArea');
const audioFile = document.getElementById('audioFile');
const fileInfo = document.getElementById('fileInfo');
const fileName = document.getElementById('fileName');
const fileSize = document.getElementById('fileSize');
const audioPlayer = document.getElementById('audioPlayer');
const audioPreview = document.getElementById('audioPreview');
const btnClear = document.getElementById('btnClear');
const btnDetect = document.getElementById('btnDetect');
const loadingSection = document.getElementById('loadingSection');
const loadingText = document.getElementById('loadingText');
const progressFill = document.getElementById('progressFill');
const resultsSection = document.getElementById('resultsSection');

// 统计数据元素
const statDuration = document.getElementById('statDuration');
const statEvents = document.getElementById('statEvents');
const statClasses = document.getElementById('statClasses');

// 结果容器
const timelineContainer = document.getElementById('timelineContainer');
const eventsContainer = document.getElementById('eventsContainer');
const weakPredictionsCard = document.getElementById('weakPredictionsCard');
const weakPredictionsContainer = document.getElementById('weakPredictionsContainer');

// 全局变量
let currentFile = null;
let currentResult = null;
let eventColorMap = {};

// 初始化
document.addEventListener('DOMContentLoaded', () => {
    initUploadArea();
    initButtons();
    checkAPIHealth();
});

// 检查API健康状态
async function checkAPIHealth() {
    try {
        const response = await fetch(`${API_BASE_URL}/api/health`);
        const data = await response.json();
        console.log('API Health:', data);
    } catch (error) {
        console.warn('API Health check failed:', error);
    }
}

// 初始化上传区域
function initUploadArea() {
    // 点击上传
    uploadArea.addEventListener('click', () => {
        audioFile.click();
    });

    // 文件选择
    audioFile.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFileSelection(e.target.files[0]);
        }
    });

    // 拖拽上传
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('drag-over');
    });

    uploadArea.addEventListener('dragleave', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('drag-over');
    });

    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('drag-over');
        
        if (e.dataTransfer.files.length > 0) {
            const file = e.dataTransfer.files[0];
            if (isValidAudioFile(file)) {
                handleFileSelection(file);
            } else {
                showToast('请上传有效的音频文件', 'error');
            }
        }
    });
}

// 初始化按钮
function initButtons() {
    btnClear.addEventListener('click', clearFile);
    btnDetect.addEventListener('click', startDetection);
}

// 验证音频文件
function isValidAudioFile(file) {
    const validTypes = [
        'audio/wav', 'audio/x-wav', 'audio/mpeg', 'audio/mp3',
        'audio/flac', 'audio/x-flac', 'audio/ogg', 'audio/vorbis',
        'audio/mp4', 'audio/x-m4a', 'video/mp4'
    ];
    
    const validExtensions = ['.wav', '.mp3', '.flac', '.ogg', '.m4a'];
    const extension = '.' + file.name.split('.').pop().toLowerCase();
    
    return validTypes.includes(file.type) || validExtensions.includes(extension);
}

// 处理文件选择
function handleFileSelection(file) {
    currentFile = file;
    
    // 显示文件信息
    fileName.textContent = file.name;
    fileSize.textContent = formatFileSize(file.size);
    fileInfo.style.display = 'block';
    
    // 显示音频播放器
    const audioURL = URL.createObjectURL(file);
    audioPreview.src = audioURL;
    audioPlayer.style.display = 'block';
    
    // 启用检测按钮
    btnDetect.disabled = false;
    
    // 隐藏之前的结果
    resultsSection.style.display = 'none';
}

// 清除文件
function clearFile() {
    currentFile = null;
    currentResult = null;
    
    // 重置文件输入
    audioFile.value = '';
    
    // 隐藏文件信息
    fileInfo.style.display = 'none';
    audioPlayer.style.display = 'none';
    
    // 禁用检测按钮
    btnDetect.disabled = true;
    
    // 隐藏结果
    resultsSection.style.display = 'none';
}

// 开始检测
async function startDetection() {
    if (!currentFile) {
        showToast('请先选择音频文件', 'error');
        return;
    }
    
    // 显示加载状态
    showLoading();
    
    // 模拟进度
    simulateProgress();
    
    try {
        // 创建FormData
        const formData = new FormData();
        formData.append('audio', currentFile);
        
        // 发送请求
        const response = await fetch(`${API_BASE_URL}/api/detect`, {
            method: 'POST',
            body: formData
        });
        
        // 完成进度
        completeProgress();
        
        if (!response.ok) {
            const errorData = await response.json();
            throw new Error(errorData.message || '检测失败');
        }
        
        const result = await response.json();
        currentResult = result;
        
        // 隐藏加载状态
        hideLoading();
        
        // 显示结果
        displayResults(result);
        
    } catch (error) {
        console.error('Detection error:', error);
        hideLoading();
        showToast(error.message || '检测失败，请重试', 'error');
    }
}

// 显示加载状态
function showLoading() {
    loadingSection.style.display = 'block';
    btnDetect.disabled = true;
    progressFill.style.width = '0%';
    loadingText.textContent = '正在分析音频...';
}

// 隐藏加载状态
function hideLoading() {
    loadingSection.style.display = 'none';
    btnDetect.disabled = false;
}

// 模拟进度
function simulateProgress() {
    let progress = 0;
    const interval = setInterval(() => {
        if (progress < 90) {
            progress += Math.random() * 15;
            if (progress > 90) progress = 90;
            progressFill.style.width = progress + '%';
            
            // 更新加载文本
            if (progress < 30) {
                loadingText.textContent = '正在加载音频...';
            } else if (progress < 60) {
                loadingText.textContent = '正在提取特征...';
            } else {
                loadingText.textContent = '正在检测事件...';
            }
        }
    }, 300);
    
    // 保存interval以便清理
    simulateProgress.interval = interval;
}

// 完成进度
function completeProgress() {
    if (simulateProgress.interval) {
        clearInterval(simulateProgress.interval);
    }
    progressFill.style.width = '100%';
    loadingText.textContent = '检测完成！';
}

// 显示结果
function displayResults(result) {
    // 更新统计数据
    statDuration.textContent = result.duration.toFixed(2);
    statEvents.textContent = result.num_events;
    
    // 计算涉及的类别数
    const uniqueClasses = new Set(result.events.map(e => e.label));
    statClasses.textContent = uniqueClasses.size;
    
    // 构建事件颜色映射
    buildEventColorMap(result);
    
    // 渲染时间线
    renderTimeline(result);
    
    // 渲染事件列表
    renderEventsList(result);
    
    // 渲染弱标签预测
    renderWeakPredictions(result);
    
    // 显示结果区域
    resultsSection.style.display = 'block';
    
    // 滚动到结果区域
    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// 构建事件颜色映射
function buildEventColorMap(result) {
    eventColorMap = {};
    
    // 收集所有唯一事件类别
    const allClasses = [
        ...new Set(result.events.map(e => e.label)),
        ...new Set(result.weak_predictions.map(e => e.label))
    ];
    
    // 为每个类别分配颜色
    allClasses.forEach((cls, index) => {
        eventColorMap[cls] = EVENT_COLORS[index % EVENT_COLORS.length];
    });
}

// 获取事件颜色
function getEventColor(label) {
    return eventColorMap[label] || EVENT_COLORS[0];
}

// 渲染时间线
function renderTimeline(result) {
    const duration = result.duration;
    const events = result.events;
    
    let html = '';
    
    // 时间轴
    html += '<div class="timeline-axis">';
    html += '<div class="timeline-events">';
    
    // 渲染事件
    events.forEach((event, index) => {
        const startPercent = (event.start_time / duration) * 100;
        const endPercent = (event.end_time / duration) * 100;
        const widthPercent = endPercent - startPercent;
        const color = getEventColor(event.label);
        
        // 确保事件块足够宽以便显示
        const minWidth = 5;
        const actualWidth = Math.max(widthPercent, minWidth);
        const actualStart = widthPercent < minWidth ? 
            Math.max(0, startPercent - (minWidth - widthPercent) / 2) : startPercent;
        
        html += `
            <div class="timeline-event" 
                 style="left: ${actualStart}%; width: ${actualWidth}%; background: ${color};"
                 title="${event.label} (${event.start_time.toFixed(2)}s - ${event.end_time.toFixed(2)}s)"
                 data-index="${index}">
                ${widthPercent > 15 ? `<span class="timeline-event-label">${event.label}</span>` : ''}
            </div>
        `;
    });
    
    html += '</div></div>';
    
    // 时间刻度
    html += '<div class="timeline-ticks">';
    const numTicks = 10;
    for (let i = 0; i <= numTicks; i++) {
        const time = (duration / numTicks) * i;
        html += `<span>${time.toFixed(1)}s</span>`;
    }
    html += '</div>';
    
    // 图例
    const uniqueClasses = [...new Set(events.map(e => e.label))];
    if (uniqueClasses.length > 0) {
        html += '<div class="event-legend">';
        uniqueClasses.forEach(cls => {
            const color = getEventColor(cls);
            html += `
                <div class="legend-item">
                    <span class="legend-color" style="background: ${color};"></span>
                    <span>${cls}</span>
                </div>
            `;
        });
        html += '</div>';
    }
    
    timelineContainer.innerHTML = html;
    
    // 添加事件点击监听
    const timelineEvents = timelineContainer.querySelectorAll('.timeline-event');
    timelineEvents.forEach(el => {
        el.addEventListener('click', () => {
            const index = parseInt(el.dataset.index);
            highlightEvent(index);
        });
    });
}

// 渲染事件列表
function renderEventsList(result) {
    const events = result.events;
    
    if (events.length === 0) {
        eventsContainer.innerHTML = `
            <div class="empty-state">
                <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <path d="M12 9V13M12 17H12.01M21 12C21 16.9706 16.9706 21 12 21C7.02944 21 3 16.9706 3 12C3 7.02944 7.02944 3 12 3C16.9706 3 21 7.02944 21 12Z" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
                </svg>
                <p>未检测到任何声音事件</p>
            </div>
        `;
        return;
    }
    
    let html = '';
    
    events.forEach((event, index) => {
        const color = getEventColor(event.label);
        const duration = event.end_time - event.start_time;
        const confidencePercent = (event.confidence * 100).toFixed(1);
        
        html += `
            <div class="event-item" data-index="${index}">
                <div class="event-color" style="background: ${color};"></div>
                <div class="event-content">
                    <div class="event-header">
                        <span class="event-label">${event.label}</span>
                        <span class="event-confidence">置信度: ${confidencePercent}%</span>
                    </div>
                    <div class="event-time">
                        <span>${event.start_time.toFixed(2)}s - ${event.end_time.toFixed(2)}s</span>
                        <span class="event-duration">持续 ${duration.toFixed(2)}s</span>
                    </div>
                </div>
            </div>
        `;
    });
    
    eventsContainer.innerHTML = html;
    
    // 添加事件点击监听
    const eventItems = eventsContainer.querySelectorAll('.event-item');
    eventItems.forEach(el => {
        el.addEventListener('click', () => {
            const index = parseInt(el.dataset.index);
            highlightEvent(index);
        });
    });
}

// 渲染弱标签预测
function renderWeakPredictions(result) {
    const weakPredictions = result.weak_predictions;
    
    if (!weakPredictions || weakPredictions.length === 0) {
        weakPredictionsCard.style.display = 'none';
        return;
    }
    
    weakPredictionsCard.style.display = 'block';
    
    let html = '';
    
    weakPredictions.forEach(pred => {
        const color = getEventColor(pred.label);
        const confidencePercent = (pred.confidence * 100).toFixed(1);
        const barWidth = Math.min(100, Math.max(10, pred.confidence * 100));
        
        html += `
            <div class="weak-prediction-item">
                <span class="weak-prediction-label">${pred.label}</span>
                <div class="weak-prediction-bar">
                    <div class="weak-prediction-fill" 
                         style="width: ${barWidth}%; background: ${color};"></div>
                </div>
                <span class="weak-prediction-conf">${confidencePercent}%</span>
            </div>
        `;
    });
    
    weakPredictionsContainer.innerHTML = html;
}

// 高亮事件
function highlightEvent(index) {
    // 滚动到音频播放器
    audioPlayer.scrollIntoView({ behavior: 'smooth', block: 'center' });
    
    // 尝试跳转到事件开始时间
    if (currentResult && currentResult.events[index]) {
        const event = currentResult.events[index];
        try {
            audioPreview.currentTime = event.start_time;
            // 播放一小段
            // audioPreview.play();
        } catch (e) {
            console.log('Could not set audio time:', e);
        }
    }
    
    // 高亮列表项
    const eventItems = eventsContainer.querySelectorAll('.event-item');
    eventItems.forEach((el, i) => {
        if (i === index) {
            el.style.background = 'var(--primary-light)';
            el.style.transform = 'translateX(4px)';
        } else {
            el.style.background = 'var(--bg-tertiary)';
            el.style.transform = 'none';
        }
    });
    
    // 高亮时间线事件
    const timelineEvents = timelineContainer.querySelectorAll('.timeline-event');
    timelineEvents.forEach((el, i) => {
        if (i === index) {
            el.style.transform = 'scaleY(1.3)';
            el.style.zIndex = '20';
            el.style.boxShadow = 'var(--shadow-lg)';
        } else {
            el.style.transform = 'none';
            el.style.zIndex = '1';
            el.style.boxShadow = 'var(--shadow-sm)';
        }
    });
    
    // 一段时间后恢复
    setTimeout(() => {
        eventItems.forEach(el => {
            el.style.background = 'var(--bg-tertiary)';
            el.style.transform = 'none';
        });
        
        timelineEvents.forEach(el => {
            el.style.transform = 'none';
            el.style.zIndex = '1';
            el.style.boxShadow = 'var(--shadow-sm)';
        });
    }, 2000);
}

// 工具函数
function formatFileSize(bytes) {
    if (bytes === 0) return '0 Bytes';
    
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}

// 显示提示消息
function showToast(message, type = 'info') {
    // 创建toast元素
    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    toast.textContent = message;
    
    // 添加样式
    Object.assign(toast.style, {
        position: 'fixed',
        top: '20px',
        right: '20px',
        padding: '12px 24px',
        borderRadius: '8px',
        color: 'white',
        fontSize: '14px',
        fontWeight: '500',
        zIndex: '10000',
        animation: 'slideIn 0.3s ease',
        background: type === 'error' ? '#ef4444' : 
                    type === 'success' ? '#10b981' : '#6366f1'
    });
    
    // 添加到文档
    document.body.appendChild(toast);
    
    // 自动移除
    setTimeout(() => {
        toast.style.animation = 'slideOut 0.3s ease';
        setTimeout(() => {
            document.body.removeChild(toast);
        }, 300);
    }, 3000);
}

// 添加动画样式
const style = document.createElement('style');
style.textContent = `
    @keyframes slideIn {
        from {
            transform: translateX(100%);
            opacity: 0;
        }
        to {
            transform: translateX(0);
            opacity: 1;
        }
    }
    
    @keyframes slideOut {
        from {
            transform: translateX(0);
            opacity: 1;
        }
        to {
            transform: translateX(100%);
            opacity: 0;
        }
    }
`;
document.head.appendChild(style);
