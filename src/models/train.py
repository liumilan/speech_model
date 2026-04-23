import os
import sys
import torch

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.data.dataset import SoundEventDataset, create_dataloader
from src.models.model import build_model
from src.models.trainer import SEDTrainer


def main():
    """
    主训练函数
    在CPU上训练声音事件检测模型
    """
    # 配置参数
    config = {
        'data_dir': os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'synthetic'),
        'save_dir': os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'models'),
        'sample_rate': 16000,
        'n_mels': 64,
        'n_fft': 2048,
        'hop_length': 512,
        'max_duration': 10.0,
        'batch_size': 4,  # 小批次适合CPU
        'learning_rate': 1e-4,
        'weight_decay': 1e-5,
        'epochs': 20,  # 较少的epoch数适合快速测试
        'early_stopping_patience': 5,
        'device': 'cpu',
        'use_mean_teacher': True,  # 使用Mean Teacher半监督学习
        'consistency_weight': 0.5,
        'consistency_rampup_epochs': 10
    }
    
    # 计算最大样本数和帧数
    max_samples = int(config['max_duration'] * config['sample_rate'])
    n_frames = int(max_samples / config['hop_length']) + 1
    
    print("=" * 60)
    print("声音事件检测模型训练")
    print("=" * 60)
    print(f"设备: {config['device']}")
    print(f"数据目录: {config['data_dir']}")
    print(f"模型保存目录: {config['save_dir']}")
    print(f"批次大小: {config['batch_size']}")
    print(f"训练轮数: {config['epochs']}")
    print("=" * 60)
    
    # 创建目录
    os.makedirs(config['save_dir'], exist_ok=True)
    
    # 加载事件类别
    event_classes_file = os.path.join(config['data_dir'], 'event_classes.json')
    import json
    with open(event_classes_file, 'r', encoding='utf-8') as f:
        event_classes = json.load(f)
    
    print(f"事件类别: {event_classes}")
    print(f"类别数量: {len(event_classes)}")
    
    # 创建数据集
    print("\n加载数据集...")
    
    # 训练集
    train_dataset = SoundEventDataset(
        data_dir=os.path.join(config['data_dir'], 'train'),
        annotations_file=os.path.join(config['data_dir'], 'train', 'annotations.json'),
        sample_rate=config['sample_rate'],
        feature_type='mel',
        n_mels=config['n_mels'],
        n_fft=config['n_fft'],
        hop_length=config['hop_length'],
        max_duration=config['max_duration'],
        augment=True,
        augment_prob=0.5,
        event_classes=event_classes,
        is_synthetic=True
    )
    
    # 验证集
    val_dataset = SoundEventDataset(
        data_dir=os.path.join(config['data_dir'], 'val'),
        annotations_file=os.path.join(config['data_dir'], 'val', 'annotations.json'),
        sample_rate=config['sample_rate'],
        feature_type='mel',
        n_mels=config['n_mels'],
        n_fft=config['n_fft'],
        hop_length=config['hop_length'],
        max_duration=config['max_duration'],
        augment=False,
        event_classes=event_classes,
        is_synthetic=True
    )
    
    # 测试集
    test_dataset = SoundEventDataset(
        data_dir=os.path.join(config['data_dir'], 'test'),
        annotations_file=os.path.join(config['data_dir'], 'test', 'annotations.json'),
        sample_rate=config['sample_rate'],
        feature_type='mel',
        n_mels=config['n_mels'],
        n_fft=config['n_fft'],
        hop_length=config['hop_length'],
        max_duration=config['max_duration'],
        augment=False,
        event_classes=event_classes,
        is_synthetic=True
    )
    
    print(f"训练集样本数: {len(train_dataset)}")
    print(f"验证集样本数: {len(val_dataset)}")
    print(f"测试集样本数: {len(test_dataset)}")
    
    # 创建数据加载器
    print("\n创建数据加载器...")
    
    train_loader = create_dataloader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=0,  # CPU训练时使用0个worker
        pin_memory=False
    )
    
    val_loader = create_dataloader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )
    
    test_loader = create_dataloader(
        test_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )
    
    # 构建模型
    print("\n构建模型...")
    
    model = build_model(
        n_mels=config['n_mels'],
        n_classes=len(event_classes),
        n_frames=n_frames,
        conv_channels=[16, 32, 64],  # 较浅的网络适合CPU
        rnn_hidden_size=64,  # 较小的隐藏层
        rnn_num_layers=1,  # 较少的RNN层
        bidirectional=True,
        dropout=0.1
    )
    
    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数数量: {total_params:,}")
    print(f"可训练参数数量: {trainable_params:,}")
    
    # 创建训练器
    print("\n创建训练器...")
    
    trainer = SEDTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        event_classes=event_classes,
        device=config['device'],
        learning_rate=config['learning_rate'],
        weight_decay=config['weight_decay'],
        epochs=config['epochs'],
        early_stopping_patience=config['early_stopping_patience'],
        save_dir=config['save_dir'],
        use_half_precision=False,  # CPU不使用半精度
        use_mean_teacher=config['use_mean_teacher'],
        consistency_weight=config['consistency_weight'],
        consistency_rampup_epochs=config['consistency_rampup_epochs']
    )
    
    # 开始训练
    print("\n开始训练...")
    print("=" * 60)
    
    results = trainer.train()
    
    print("=" * 60)
    print("训练完成！")
    print(f"最佳验证F1分数: {results['best_val_f1']:.4f}")
    print(f"模型已保存到: {config['save_dir']}")
    
    return results


if __name__ == '__main__':
    main()
