# 海上风电场雷达影响评估系统

## 项目简介

本项目是一个专业的雷达仿真与评估系统，专门用于评估海上风电场对雷达目标检测性能的影响。系统支持WGS84坐标系、多目标检测和科学量化评估。

## 功能特性

- **WGS84坐标支持**: 真实地理坐标系统
- **36台风机构成的风电场**: 完整的风电场建模
- **多目标检测**: 支持飞机和舰船目标检测
- **科学量化评估**: 检测概率、虚警率等性能指标评估
- **专业报告生成**: 图文并茂的分析报告

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行评估系统

```bash
cd src
python main.py
```

### 3. 查看结果

结果将保存在 `outputs/` 目录下，包括：
- 评估报告 (HTML/JSON格式)
- 性能指标数据
- 可视化图表

## 项目结构

```
radar_wind_farm_impact/
├── config/              # 配置文件
├── data/               # 数据文件
├── src/                # 源代码
├── outputs/            # 输出结果
├── tests/              # 测试文件
└── requirements.txt    # Python依赖
```

## 配置说明

系统支持以下配置文件：
- `config/wind_farm.yaml`: 风电场配置
- `config/radar_sites.yaml`: 雷达站点配置  
- `config/targets.yaml`: 目标配置
- `config/evaluation.yaml`: 评估参数配置

## 使用示例

```python
from src.main import OffshoreWindFarmRadarImpactAssessment

# 初始化评估系统
assessment_system = OffshoreWindFarmRadarImpactAssessment("config")

# 运行完整评估
results = assessment_system.run_complete_assessment("scenario_1")

# 运行敏感性分析
sensitivity_params = {
    "wind_farm_layout": ["grid", "circular"],
    "radar_frequency": [3e9, 9.4e9, 15e9]
}
sensitivity_results = assessment_system.run_sensitivity_analysis(sensitivity_params)
```

## 技术支持

如有问题，请联系项目维护团队。
