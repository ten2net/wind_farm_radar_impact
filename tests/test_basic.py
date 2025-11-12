import unittest
import sys
import os

# 添加src目录到Python路径
sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))

from core.config_manager import ConfigManager

class TestConfigManager(unittest.TestCase):
    """配置管理器测试"""
    
    def setUp(self):
        self.config_manager = ConfigManager("../config/wind_farm.yaml")
    
    def test_config_loading(self):
        """测试配置加载"""
        self.assertIsNotNone(self.config_manager._config)
        self.assertIn('wind_farm', self.config_manager._config)
    
    def test_config_get(self):
        """测试配置获取"""
        value = self.config_manager.get('wind_farm.name')
        self.assertEqual(value, "东海示范风电场")

if __name__ == '__main__':
    unittest.main()
