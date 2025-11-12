#!/bin/bash

# 雷达风电场影响评估系统安装脚本

echo "开始安装雷达风电场影响评估系统..."

# 检查Python版本
python_version=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
required_version="3.8"

if [ $(echo "$python_version >= $required_version" | bc -l) -eq 1 ]; then
    echo "Python版本检查通过: $python_version"
else
    echo "错误: 需要Python 3.8或更高版本，当前版本: $python_version"
    exit 1
fi

# 安装Python依赖
echo "安装Python依赖..."
pip3 install -r requirements.txt

if [ $? -eq 0 ]; then
    echo "依赖安装成功"
else
    echo "依赖安装失败，请手动检查"
    exit 1
fi

# 创建必要的目录
echo "创建必要的目录..."
mkdir -p data/wind_turbine_models
mkdir -p outputs/reports
mkdir -p outputs/figures
mkdir -p outputs/data

# 下载示例风机模型（如果需要）
echo "下载示例风机模型..."
# 这里可以添加下载风机模型的代码

echo "安装完成！"
echo "请参考README.md文件了解如何使用本系统"
