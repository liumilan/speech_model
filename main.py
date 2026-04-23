#!/usr/bin/env python3
"""
声音事件检测系统 - 主启动脚本
用于启动整个声音事件检测系统（后端服务 + 前端界面）
"""

import os
import sys
import argparse


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='声音事件检测系统 - Sound Event Detection System'
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        default='demo',
        choices=['demo', 'train', 'server'],
        help='运行模式: demo(演示模式), train(训练模式), server(仅服务器)'
    )
    
    parser.add_argument(
        '--host',
        type=str,
        default='0.0.0.0',
        help='服务器主机地址 (默认: 0.0.0.0)'
    )
    
    parser.add_argument(
        '--port',
        type=int,
        default=5001,
        help='服务器端口 (默认: 5001)'
    )
    
    parser.add_argument(
        '--epochs',
        type=int,
        default=20,
        help='训练轮数 (默认: 20)'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=4,
        help='批次大小 (默认: 4)'
    )
    
    return parser.parse_args()


def run_demo_mode(host: str, port: int):
    """运行演示模式"""
    print("启动演示模式...")
    
    # 添加项目路径
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    
    from src.api.run_server import main as run_server_main
    
    # 启动服务器
    run_server_main()


def run_train_mode(epochs: int, batch_size: int):
    """运行训练模式"""
    print("启动训练模式...")
    print(f"训练轮数: {epochs}")
    print(f"批次大小: {batch_size}")
    
    # 添加项目路径
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    
    from src.models.train import main as train_main
    
    # 运行训练
    train_main()


def run_server_mode(host: str, port: int):
    """运行服务器模式"""
    print("启动服务器模式...")
    print(f"服务器地址: http://{host}:{port}")
    
    # 添加项目路径
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    
    from src.api.app import run_server
    
    # 启动服务器
    run_server(
        host=host,
        port=port,
        debug=False
    )


def main():
    """主函数"""
    args = parse_args()
    
    print("=" * 60)
    print("声音事件检测系统")
    print("Sound Event Detection System")
    print("基于异构数据和缺失标签的半监督学习")
    print("=" * 60)
    print(f"运行模式: {args.mode}")
    
    if args.mode == 'demo':
        run_demo_mode(args.host, args.port)
    elif args.mode == 'train':
        run_train_mode(args.epochs, args.batch_size)
    elif args.mode == 'server':
        run_server_mode(args.host, args.port)
    else:
        print(f"未知的运行模式: {args.mode}")
        sys.exit(1)


if __name__ == '__main__':
    main()
