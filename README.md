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

### 0. 构建运行环境

```bash
docker build --build-arg HTTPS_PROXY=http://192.168.200.24:7890 --build-arg HTTP_PROXY=http://192.168.200.24:7890 -t cc/cuda:13.0.2-cudnn-devel-ubuntu22.04 .
# 启动环境
chmod +x start_dev_container.sh
./start_dev_container.sh
# 或使用NVIDIA官方的镜像(无python、git和uv)nvidia/cuda:13.0.2-cudnn-devel-ubuntu22.04启动容器
docker run -it --shm-size=1g --ulimit memlock=-1 --ulimit stack=67108864 \
           --runtime nvidia -v ${PWD}:/workspace \
           --name radar_wfi --restart=always nvidia/cuda:13.0.2-cudnn-devel-ubuntu22.04 bash
# 然后在容器中安装python3、git、uv
apt update -o Acquire::AllowInsecureRepositories=true && \
    apt install -y --no-install-recommends git && \
    apt install -y --allow-unauthenticated python3 python3-pip python-is-python3  && \
    pip install uv
# 或直接使用前面构建的带环境(有python、git和uv)的cc/cuda:13.0.2-cudnn-devel-ubuntu22.04启动容器
docker run -it --shm-size=1g --ulimit memlock=-1 --ulimit stack=67108864 \
           --runtime nvidia -v ${PWD}:/workspace \
           --name radar_wfi --restart=always cc/cuda:13.0.2-cudnn-devel-ubuntu22.04 bash
```

### 1. 安装依赖

```bash
uv sync
uv pip install -e .
```

### 2. 运行评估系统

```bash
main
或
uv run -m wind_farm_radar_impact
或
uv run -m wind_farm_radar_impact.main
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
├── logs/               # 日志文件
├── src/                # 源代码
├── outputs/            # 输出结果
├── tests/              # 测试文件
└── Dockerfile          # 构建开发和运行环境的Docker镜像
└── requirements.txt    # Python依赖
└── requirements.txt    # Python依赖
└── requirements.txt    # Python依赖
```

## 配置说明

系统支持以下配置文件：
- `config/wind_farm.yaml`: 风电场配置
- `config/radar_sites.yaml`: 雷达站点配置  
- `config/targets.yaml`: 目标配置
- `config/evaluation.yaml`: 评估参数配置
- `config/signal_processing.yaml`: 信号处理参数配置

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
