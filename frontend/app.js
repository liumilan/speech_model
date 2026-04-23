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

// ==================== 新增功能 ====================

// 事件类别中文映射
const EVENT_LABELS = [
    'Speech', 'Dog', 'Cat', 'Alarm', 
    'Baby', 'Siren', 'Vehicle', 'Knock',
    'Door', 'Water', 'Telephone', 'Bird',
    'Wind', 'Rain', 'Thunder', 'Music'
];

const EVENT_LABELS_ZH = {
    'Speech': '人声',
    'Dog': '狗叫',
    'Cat': '猫叫',
    'Alarm': '警报',
    'Baby': '婴儿哭声',
    'Siren': '警笛声',
    'Vehicle': '车辆',
    'Knock': '敲门声',
    'Door': '门铃声',
    'Water': '水声',
    'Telephone': '电话声',
    'Bird': '鸟叫',
    'Wind': '风声',
    'Rain': '雨声',
    'Thunder': '雷声',
    'Music': '音乐'
};

// ==================== 标签页导航 ====================
let tabs = [];
let tabContents = [];

// DOM元素 - 新添加的
let spectrogramCanvas;
let spectrogramOverlay;

// 训练相关DOM元素
let btnTrainStart;
let btnTrainStop;
let trainingStatus;
let statusCurrentEpoch;
let statusTotalEpochs;
let statusCurrentLoss;
let statusValLoss;
let statusBestF1;
let logContainer;

// 数据集相关DOM元素
let datasetStatsContainer;

// 图表相关
let lossChart = null;
let f1Chart = null;
let accuracyChart = null;

// 训练状态
let isTraining = false;
let trainingInterval = null;

// 初始化 - 扩展
const originalInit = document.addEventListener;
document.addEventListener('DOMContentLoaded', () => {
    initTabs();
    initUploadArea();
    initButtons();
    initSpectrogram();
    initTrainingControls();
    initCharts();
    loadEventClasses();
    checkAPIHealth();
});

// 初始化标签页
function initTabs() {
    tabs = document.querySelectorAll('.tab-item');
    tabContents = document.querySelectorAll('.tab-content');
    
    tabs.forEach((tab, index) => {
        tab.addEventListener('click', () => {
            switchTab(index);
        });
    });
    
    // 默认显示第一个标签页
    if (tabs.length > 0) {
        switchTab(0);
    }
}

function switchTab(index) {
    tabs.forEach((tab, i) => {
        tab.classList.toggle('active', i === index);
    });
    
    tabContents.forEach((content, i) => {
        content.classList.toggle('active', i === index);
    });
    
    // 如果切换到训练标签页，加载数据
    if (index === 1) {
        loadTrainingHistory();
    }
    // 如果切换到数据标签页，加载数据集信息
    else if (index === 2) {
        loadDatasetInfo();
    }
}

// ==================== 频谱图功能 ====================
function initSpectrogram() {
    spectrogramCanvas = document.getElementById('spectrogramCanvas');
    spectrogramOverlay = document.getElementById('spectrogramOverlay');
    
    if (!spectrogramCanvas) return;
    
    // 设置canvas尺寸
    resizeSpectrogramCanvas();
    window.addEventListener('resize', resizeSpectrogramCanvas);
}

function resizeSpectrogramCanvas() {
    if (!spectrogramCanvas) return;
    
    const container = spectrogramCanvas.parentElement;
    if (!container) return;
    
    const rect = container.getBoundingClientRect();
    spectrogramCanvas.width = rect.width;
    spectrogramCanvas.height = rect.height;
}

// 绘制频谱图
function drawSpectrogram(spectrogramData, events = []) {
    if (!spectrogramCanvas) return;
    
    const canvas = spectrogramCanvas;
    const ctx = canvas.getContext('2d');
    
    const width = canvas.width;
    const height = canvas.height;
    
    // 清除画布
    ctx.clearRect(0, 0, width, height);
    
    if (!spectrogramData || !spectrogramData.data) {
        drawEmptySpectrogram(ctx, width, height);
        return;
    }
    
    const data = spectrogramData.data;
    const nFrames = spectrogramData.n_frames || data.length;
    const nMels = spectrogramData.n_mels || (data[0] ? data[0].length : 64);
    
    // 找到数据的最小值和最大值用于归一化
    let minVal = Infinity;
    let maxVal = -Infinity;
    
    data.forEach(row => {
        row.forEach(val => {
            if (val < minVal) minVal = val;
            if (val > maxVal) maxVal = val;
        });
    });
    
    // 绘制频谱图
    for (let i = 0; i < nFrames; i++) {
        const x = (i / nFrames) * width;
        const xNext = ((i + 1) / nFrames) * width;
        const barWidth = Math.max(1, xNext - x);
        
        for (let j = 0; j < nMels; j++) {
            const value = data[i] ? data[i][nMels - 1 - j] : 0;
            const normalized = maxVal !== minVal ? (value - minVal) / (maxVal - minVal) : 0.5;
            
            const y = (j / nMels) * height;
            const yNext = ((j + 1) / nMels) * height;
            const barHeight = Math.max(1, yNext - y);
            
            // 使用等离子体色彩映射
            const color = getPlasmaColor(normalized);
            ctx.fillStyle = color;
            ctx.fillRect(x, y, barWidth, barHeight);
        }
    }
    
    // 绘制事件标注
    drawSpectrogramEvents(events, spectrogramData.duration || 10, width, height);
}

function drawEmptySpectrogram(ctx, width, height) {
    ctx.fillStyle = '#f3f4f6';
    ctx.fillRect(0, 0, width, height);
    
    ctx.fillStyle = '#9ca3af';
    ctx.font = '14px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('选择音频文件以查看频谱图', width / 2, height / 2);
}

// 等离子体色彩映射
function getPlasmaColor(value) {
    const v = Math.max(0, Math.min(1, value));
    
    if (v < 0.125) {
        return `rgb(${Math.round(13 + v * 1296)}, ${Math.round(8 + v * 64)}, ${Math.round(135 + v * 104)})`;
    } else if (v < 0.375) {
        const v2 = (v - 0.125) * 4;
        return `rgb(${Math.round(175 + v2 * 66)}, ${Math.round(16 + v2 * 92)}, ${Math.round(148 - v2 * 88)})`;
    } else if (v < 0.625) {
        const v2 = (v - 0.375) * 4;
        return `rgb(${Math.round(241 + v2 * 8)}, ${Math.round(108 + v2 * 100)}, ${Math.round(60 - v2 * 44)})`;
    } else if (v < 0.875) {
        const v2 = (v - 0.625) * 4;
        return `rgb(${Math.round(249 + v2 * 2)}, ${Math.round(208 + v2 * 12)}, ${Math.round(16 + v2 * 108)})`;
    } else {
        const v2 = (v - 0.875) * 8;
        return `rgb(${Math.round(251 - v2 * 99)}, ${Math.round(220 - v2 * 54)}, ${Math.round(124 + v2 * 129)})`;
    }
}

// 在频谱图上绘制事件标注
function drawSpectrogramEvents(events, duration, canvasWidth, canvasHeight) {
    if (!spectrogramOverlay) return;
    
    // 清除之前的事件标注
    spectrogramOverlay.innerHTML = '';
    
    if (!events || events.length === 0) return;
    
    // 构建事件颜色映射
    events.forEach((event, index) => {
        const color = EVENT_COLORS[index % EVENT_COLORS.length];
        
        const startPercent = (event.start_time / duration) * 100;
        const endPercent = (event.end_time / duration) * 100;
        const widthPercent = endPercent - startPercent;
        
        const eventEl = document.createElement('div');
        eventEl.className = 'spectrogram-event';
        eventEl.style.left = `${startPercent}%`;
        eventEl.style.width = `${Math.max(widthPercent, 2)}%`;
        eventEl.style.borderTopColor = color;
        
        const label = document.createElement('span');
        label.className = 'spectrogram-event-label';
        label.textContent = `${EVENT_LABELS_ZH[event.label] || event.label} (${event.start_time.toFixed(1)}s-${event.end_time.toFixed(1)}s)`;
        
        eventEl.appendChild(label);
        spectrogramOverlay.appendChild(eventEl);
    });
}

// ==================== 训练控制功能 ====================
function initTrainingControls() {
    btnTrainStart = document.getElementById('btnTrainStart');
    btnTrainStop = document.getElementById('btnTrainStop');
    trainingStatus = document.getElementById('trainingStatus');
    statusCurrentEpoch = document.getElementById('statusCurrentEpoch');
    statusTotalEpochs = document.getElementById('statusTotalEpochs');
    statusCurrentLoss = document.getElementById('statusCurrentLoss');
    statusValLoss = document.getElementById('statusValLoss');
    statusBestF1 = document.getElementById('statusBestF1');
    logContainer = document.getElementById('logContainer');
    
    if (btnTrainStart) {
        btnTrainStart.addEventListener('click', startTraining);
    }
    
    if (btnTrainStop) {
        btnTrainStop.addEventListener('click', stopTraining);
        btnTrainStop.disabled = true;
    }
    
    // 显示训练状态区域
    if (trainingStatus) {
        trainingStatus.style.display = 'block';
    }
}

async function startTraining() {
    if (isTraining) return;
    
    isTraining = true;
    updateTrainingUI(true);
    
    // 获取训练参数
    const epochs = parseInt(document.getElementById('trainEpochs')?.value || '100');
    const learningRate = parseFloat(document.getElementById('trainLearningRate')?.value || '0.0001');
    const batchSize = parseInt(document.getElementById('trainBatchSize')?.value || '32');
    
    // 清空日志
    if (logContainer) {
        logContainer.innerHTML = '';
    }
    
    addLog('info', `开始训练，参数: Epochs=${epochs}, LR=${learningRate}, BatchSize=${batchSize}`);
    
    try {
        // 发送训练请求
        const response = await fetch(`${API_BASE_URL}/api/training/start`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                epochs,
                learning_rate: learningRate,
                batch_size: batchSize
            })
        });
        
        if (!response.ok) {
            const errorData = await response.json();
            throw new Error(errorData.message || '启动训练失败');
        }
        
        const data = await response.json();
        addLog('success', '训练已启动: ' + data.message);
        
        // 开始轮询训练状态
        startTrainingPolling();
        
    } catch (error) {
        console.error('Start training error:', error);
        addLog('error', '启动训练失败: ' + error.message);
        isTraining = false;
        updateTrainingUI(false);
    }
}

function startTrainingPolling() {
    if (trainingInterval) {
        clearInterval(trainingInterval);
    }
    
    trainingInterval = setInterval(async () => {
        if (!isTraining) {
            clearInterval(trainingInterval);
            return;
        }
        
        try {
            await updateTrainingStatus();
        } catch (error) {
            console.error('Polling error:', error);
        }
    }, 2000);
}

async function updateTrainingStatus() {
    try {
        const response = await fetch(`${API_BASE_URL}/api/training/status`);
        
        if (!response.ok) {
            throw new Error('获取训练状态失败');
        }
        
        const result = await response.json();
        
        // 后端返回的数据结构: {status: 'success', training_status: {...}}
        const data = result.training_status || result;
        
        // 更新状态显示
        if (statusCurrentEpoch) statusCurrentEpoch.textContent = data.current_epoch || 0;
        if (statusTotalEpochs) statusTotalEpochs.textContent = data.total_epochs || 100;
        if (statusCurrentLoss) statusCurrentLoss.textContent = data.train_loss?.toFixed(4) || '-';
        if (statusValLoss) statusValLoss.textContent = data.val_loss?.toFixed(4) || '-';
        if (statusBestF1) statusBestF1.textContent = data.val_f1?.toFixed(4) || '-';
        
        // 检查训练是否完成
        if (data.status === 'completed' || (data.is_training === false && data.end_time)) {
            isTraining = false;
            updateTrainingUI(false);
            addLog('success', '训练已完成！');
            loadTrainingHistory();
        } else if (data.status === 'stopped') {
            isTraining = false;
            updateTrainingUI(false);
            addLog('warning', '训练已停止');
        }
        
    } catch (error) {
        console.error('Update status error:', error);
    }
}

async function stopTraining() {
    if (!isTraining) return;
    
    try {
        const response = await fetch(`${API_BASE_URL}/api/training/stop`, {
            method: 'POST'
        });
        
        if (!response.ok) {
            throw new Error('停止训练失败');
        }
        
        const data = await response.json();
        addLog('info', data.message || '正在停止训练...');
        
        isTraining = false;
        
        if (trainingInterval) {
            clearInterval(trainingInterval);
            trainingInterval = null;
        }
        
        updateTrainingUI(false);
        
    } catch (error) {
        console.error('Stop training error:', error);
        addLog('error', '停止训练失败: ' + error.message);
    }
}

function updateTrainingUI(isActive) {
    if (btnTrainStart) {
        btnTrainStart.disabled = isActive;
    }
    if (btnTrainStop) {
        btnTrainStop.disabled = !isActive;
    }
}

function addLog(level, message) {
    if (!logContainer) return;
    
    const timestamp = new Date().toLocaleTimeString();
    
    const logEntry = document.createElement('div');
    logEntry.className = 'log-entry';
    logEntry.innerHTML = `
        <span class="log-timestamp">[${timestamp}]</span>
        <span class="log-level ${level}">${level.toUpperCase()}</span>
        <span class="log-message">${message}</span>
    `;
    
    logContainer.appendChild(logEntry);
    logContainer.scrollTop = logContainer.scrollHeight;
}

// ==================== 图表功能 ====================
function initCharts() {
    // 检查Chart.js是否可用
    if (typeof Chart === 'undefined') {
        console.warn('Chart.js not loaded, skipping chart initialization');
        return;
    }
    
    const lossCtx = document.getElementById('lossChart')?.getContext('2d');
    const f1Ctx = document.getElementById('f1Chart')?.getContext('2d');
    const accuracyCtx = document.getElementById('accuracyChart')?.getContext('2d');
    
    const chartOptions = {
        responsive: true,
        maintainAspectRatio: false,
        interaction: {
            mode: 'index',
            intersect: false,
        },
        plugins: {
            legend: {
                position: 'top',
            },
            tooltip: {
                enabled: true
            }
        },
        scales: {
            x: {
                title: {
                    display: true,
                    text: 'Epoch'
                }
            },
            y: {
                beginAtZero: false
            }
        }
    };
    
    // 损失函数图表
    if (lossCtx) {
        lossChart = new Chart(lossCtx, {
            type: 'line',
            data: {
                labels: [],
                datasets: [
                    {
                        label: 'Train Loss',
                        data: [],
                        borderColor: '#6366f1',
                        backgroundColor: 'rgba(99, 102, 241, 0.1)',
                        fill: true,
                        tension: 0.4
                    },
                    {
                        label: 'Val Loss',
                        data: [],
                        borderColor: '#ef4444',
                        backgroundColor: 'rgba(239, 68, 68, 0.1)',
                        fill: true,
                        tension: 0.4
                    }
                ]
            },
            options: {
                ...chartOptions,
                plugins: {
                    ...chartOptions.plugins,
                    title: {
                        display: true,
                        text: '损失函数下降曲线'
                    }
                }
            }
        });
    }
    
    // F1分数图表
    if (f1Ctx) {
        f1Chart = new Chart(f1Ctx, {
            type: 'line',
            data: {
                labels: [],
                datasets: [
                    {
                        label: 'F1 Score',
                        data: [],
                        borderColor: '#10b981',
                        backgroundColor: 'rgba(16, 185, 129, 0.1)',
                        fill: true,
                        tension: 0.4
                    }
                ]
            },
            options: {
                ...chartOptions,
                plugins: {
                    ...chartOptions.plugins,
                    title: {
                        display: true,
                        text: 'F1分数提升曲线'
                    }
                },
                scales: {
                    ...chartOptions.scales,
                    y: {
                        beginAtZero: true,
                        max: 1
                    }
                }
            }
        });
    }
    
    // 准确率图表
    if (accuracyCtx) {
        accuracyChart = new Chart(accuracyCtx, {
            type: 'line',
            data: {
                labels: [],
                datasets: [
                    {
                        label: 'Accuracy',
                        data: [],
                        borderColor: '#f59e0b',
                        backgroundColor: 'rgba(245, 158, 11, 0.1)',
                        fill: true,
                        tension: 0.4
                    }
                ]
            },
            options: {
                ...chartOptions,
                plugins: {
                    ...chartOptions.plugins,
                    title: {
                        display: true,
                        text: '模型准确率曲线'
                    }
                },
                scales: {
                    ...chartOptions.scales,
                    y: {
                        beginAtZero: true,
                        max: 1
                    }
                }
            }
        });
    }
}

async function loadTrainingHistory() {
    try {
        const response = await fetch(`${API_BASE_URL}/api/training/metrics`);
        
        if (!response.ok) {
            throw new Error('获取训练历史失败');
        }
        
        const result = await response.json();
        
        // 后端返回的数据格式: {status: 'success', metrics: {...}}
        const data = result.metrics || result;
        
        // 转换为前端期望的格式
        const chartData = {
            epochs: data.epochs || [],
            train_loss: data.train_loss || [],
            val_loss: data.val_loss || [],
            f1_score: data.val_f1 || data.f1_score || [],
            accuracy: data.accuracy || []
        };
        
        updateCharts(chartData);
        
        // 添加日志
        if (data.best_epoch && data.best_f1) {
            addLog('info', `最佳Epoch: ${data.best_epoch}, 最佳F1: ${data.best_f1.toFixed(4)}`);
        }
        if (data.final_loss) {
            addLog('info', `最终Loss: ${data.final_loss.toFixed(4)}`);
        }
        
    } catch (error) {
        console.error('Load training history error:', error);
        // 使用模拟数据
        loadDummyTrainingHistory();
    }
}

async function loadTrainingMetrics() {
    // 这个函数已被整合到 loadTrainingHistory 中
    return;
}

function updateCharts(historyData) {
    if (!lossChart && !f1Chart && !accuracyChart) return;
    
    const epochs = historyData.epochs || [];
    const labels = epochs.map((e, i) => (i + 1).toString());
    
    if (lossChart) {
        lossChart.data.labels = labels;
        lossChart.data.datasets[0].data = historyData.train_loss || [];
        lossChart.data.datasets[1].data = historyData.val_loss || [];
        lossChart.update();
    }
    
    if (f1Chart) {
        f1Chart.data.labels = labels;
        f1Chart.data.datasets[0].data = historyData.f1_score || [];
        f1Chart.update();
    }
    
    if (accuracyChart) {
        accuracyChart.data.labels = labels;
        accuracyChart.data.datasets[0].data = historyData.accuracy || [];
        accuracyChart.update();
    }
}

function loadDummyTrainingHistory() {
    // 生成模拟训练数据
    const epochs = 50;
    const labels = Array.from({ length: epochs }, (_, i) => (i + 1).toString());
    
    const trainLoss = [];
    const valLoss = [];
    const f1Score = [];
    const accuracy = [];
    
    for (let i = 0; i < epochs; i++) {
        // 模拟下降的损失
        const tLoss = Math.max(0.01, 1.5 * Math.exp(-i / 15) + (Math.random() - 0.5) * 0.1);
        const vLoss = Math.max(0.02, 1.8 * Math.exp(-i / 12) + (Math.random() - 0.5) * 0.15);
        
        // 模拟上升的指标
        const f1 = Math.min(0.95, 0.3 + 0.6 * (1 - Math.exp(-i / 10)) + (Math.random() - 0.5) * 0.05);
        const acc = Math.min(0.98, 0.4 + 0.55 * (1 - Math.exp(-i / 12)) + (Math.random() - 0.5) * 0.03);
        
        trainLoss.push(tLoss);
        valLoss.push(vLoss);
        f1Score.push(f1);
        accuracy.push(acc);
    }
    
    const dummyData = {
        epochs: labels,
        train_loss: trainLoss,
        val_loss: valLoss,
        f1_score: f1Score,
        accuracy: accuracy
    };
    
    updateCharts(dummyData);
    addLog('warning', '使用模拟训练数据展示');
}

// ==================== 事件类别显示 ====================
async function loadEventClasses() {
    try {
        const response = await fetch(`${API_BASE_URL}/api/event-classes`);
        
        if (!response.ok) {
            throw new Error('获取事件类别失败');
        }
        
        const data = await response.json();
        renderEventClasses(data.classes);
        
    } catch (error) {
        console.error('Load event classes error:', error);
        // 使用默认类别
        renderEventClasses(EVENT_LABELS);
    }
}

function renderEventClasses(classes) {
    const container = document.getElementById('eventClassesGrid');
    if (!container) return;
    
    let html = '';
    
    classes.forEach((cls, index) => {
        const color = EVENT_COLORS[index % EVENT_COLORS.length];
        const zhLabel = EVENT_LABELS_ZH[cls] || cls;
        
        html += `
            <div class="event-class-item">
                <span class="event-class-color" style="background: ${color};"></span>
                <span class="event-class-name">${zhLabel}</span>
            </div>
        `;
    });
    
    container.innerHTML = html;
}

// ==================== 扩展原有的检测功能 ====================
const originalDisplayResults = displayResults;

function displayResults(result) {
    // 调用原有的显示逻辑
    originalDisplayResults(result);
    
    // 新添加：显示频谱图
    if (result.spectrogram) {
        resizeSpectrogramCanvas();
        drawSpectrogram(result.spectrogram, result.events);
    }
}

// 扩展文件选择时显示频谱图
const originalHandleFileSelection = handleFileSelection;

function handleFileSelection(file) {
    originalHandleFileSelection(file);
    
    // 尝试立即显示频谱图（通过API）
    // 这会在检测时完成，这里先清空
    if (spectrogramCanvas) {
        const ctx = spectrogramCanvas.getContext('2d');
        drawEmptySpectrogram(ctx, spectrogramCanvas.width, spectrogramCanvas.height);
    }
}

// ==================== 数据集信息加载 ====================
async function loadDatasetInfo() {
    try {
        const response = await fetch(`${API_BASE_URL}/api/dataset/info`);
        
        if (!response.ok) {
            throw new Error('获取数据集信息失败');
        }
        
        const result = await response.json();
        const data = result.dataset_info || result;
        
        renderDatasetStats(data);
        
    } catch (error) {
        console.error('Load dataset info error:', error);
        // 使用默认数据
        renderDatasetStats({
            synthetic_data_dir: 'data/synthetic',
            models_dir: 'data/models',
            train_samples: 70,
            val_samples: 15,
            test_samples: 15,
            event_classes: EVENT_LABELS
        });
    }
}

function renderDatasetStats(data) {
    const container = document.getElementById('datasetStats');
    if (!container) return;
    
    const trainSamples = data.train_samples || 70;
    const valSamples = data.val_samples || 15;
    const testSamples = data.test_samples || 15;
    const totalSamples = trainSamples + valSamples + testSamples;
    
    const html = `
        <div class="dataset-stat-card">
            <div class="dataset-stat-label">总样本数</div>
            <div class="dataset-stat-value">${totalSamples}</div>
        </div>
        <div class="dataset-stat-card">
            <div class="dataset-stat-label">训练集</div>
            <div class="dataset-stat-value">${trainSamples}</div>
        </div>
        <div class="dataset-stat-card">
            <div class="dataset-stat-label">验证集</div>
            <div class="dataset-stat-value">${valSamples}</div>
        </div>
        <div class="dataset-stat-card">
            <div class="dataset-stat-label">测试集</div>
            <div class="dataset-stat-value">${testSamples}</div>
        </div>
    `;
    
    container.innerHTML = html;
}
