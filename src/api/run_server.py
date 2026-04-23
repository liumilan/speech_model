#!/usr/bin/env python3
"""
快速启动脚本
用于快速启动声音事件检测系统的后端服务
使用预初始化的模型（随机权重）进行演示
"""

import os
import sys

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.api.app import run_server


def main():
    """主函数"""
    print("=" * 60)
    print("声音事件检测系统 - 快速启动")
    print("Sound Event Detection System - Quick Start")
    print("=" * 60)
    
    # 启动服务器
    print("\n启动后端服务...")
    print(f"服务地址: http://localhost:5001")
    print(f"前端界面: http://localhost:5001/")
    print("=" * 60)
    print("提示: 这是一个演示模式，使用随机初始化的模型。")
    print("      检测结果仅供演示，不代表真实模型性能。")
    print("      如需训练真实模型，请运行 src/models/train.py")
    print("=" * 60)
    
    # 启动服务器
    run_server(
        host='0.0.0.0',
        port=5001,
        debug=False
    )


if __name__ == '__main__':
    main()
