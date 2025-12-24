"""
材料结构生成器模块
将扩散模型生成的表示转换为实际的晶体结构
"""

import os
import sys
import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Optional, Tuple
from pymatgen.core import Structure, Lattice, Element
from torch_geometric.data import Data
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 添加项目路径以导入 dataset 模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 从 material_dataset 导入统一的元素映射
from dataset.material_dataset import SUPPORTED_ELEMENTS, ELEMENT_TO_IDX, IDX_TO_ELEMENT, NUM_ATOM_TYPES

# 兼容性别名
COMMON_2D_ELEMENTS = SUPPORTED_ELEMENTS


class StructureGenerator(nn.Module):
    """
    材料结构生成器
    
    负责将扩散模型的输出转换为有效的晶体结构，
    并确保生成的结构满足物理约束。
    """
    
    def __init__(self,
                 diffusion_model: nn.Module,
                 num_atom_types: int = NUM_ATOM_TYPES,
                 default_vacuum: float = 15.0,
                 min_bond_length: float = 0.8,  # 放宽最小键长限制
                 max_bond_length: float = 4.0,  # 放宽最大键长限制
                 max_z_range: float = 10.0):    # 放宽z方向跨度限制
        """
        初始化结构生成器
        
        Args:
            diffusion_model: 扩散模型
            num_atom_types: 原子类型数量
            default_vacuum: 默认真空层厚度（Å）
            min_bond_length: 最小键长（Å）
            max_bond_length: 最大键长（Å）
            max_z_range: 最大z方向跨度（Å）
        """
        super().__init__()
        self.diffusion_model = diffusion_model
        self.num_atom_types = num_atom_types
        self.default_vacuum = default_vacuum
        self.min_bond_length = min_bond_length
        self.max_bond_length = max_bond_length
        self.max_z_range = max_z_range
        
        # 晶格参数预测网络
        self.lattice_predictor = nn.Sequential(
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 6)  # a, b, c, alpha, beta, gamma
        )
    
    def generate_structures(self,
                           num_structures: int = 10,
                           num_atoms_range: Tuple[int, int] = (4, 12),
                           target_delta_g: float = 0.0,
                           target_stability: float = 0.8,
                           target_synthesizability: float = 0.8,
                           device: str = 'cpu') -> List[Structure]:
        """
        生成符合目标属性的材料结构
        
        Args:
            num_structures: 生成结构数量
            num_atoms_range: 原子数范围
            target_delta_g: 目标ΔG_H值（eV）
            target_stability: 目标稳定性（0-1）
            target_synthesizability: 目标可合成性（0-1）
            device: 计算设备
        
        Returns:
            生成的Structure对象列表
        """
        self.eval()
        structures = []
        
        # 设置目标条件
        target_conditions = torch.tensor([
            [target_delta_g, target_stability, target_synthesizability]
        ], device=device).repeat(num_structures, 1)
        
        for i in range(num_structures):
            try:
                # 随机选择原子数
                num_atoms = np.random.randint(num_atoms_range[0], num_atoms_range[1] + 1)
                
                # 从扩散模型采样
                samples = self.diffusion_model.guided_sample(
                    num_atoms=num_atoms,
                    num_samples=1,
                    target_properties=target_conditions[i:i+1],
                    device=device
                )
                
                if samples:
                    # 转换为晶体结构
                    structure = self._data_to_structure(samples[0])
                    if structure is not None:
                        # 后处理优化
                        structure = self.optimize_structure(structure, target_delta_g)
                        
                        # 再次验证
                        if self._validate_structure(structure):
                            structures.append(structure)
                            logger.info(f"成功生成结构 {i+1}/{num_structures}: {structure.formula}")
                        else:
                            logger.debug(f"优化后结构验证失败: {structure.formula}")
                        
            except Exception as e:
                logger.warning(f"生成结构 {i+1} 时出错: {e}")
                continue
        
        logger.info(f"共生成 {len(structures)} 个有效结构")
        return structures
    
    def _data_to_structure(self, data: Data) -> Optional[Structure]:
        """
        将图数据转换为pymatgen Structure
        
        Args:
            data: 图数据对象
        
        Returns:
            Structure对象或None
        """
        try:
            # 获取原子类型和坐标
            atom_indices = data.x.cpu().numpy().flatten()
            coords = data.pos.cpu().numpy()
            
            logger.debug(f"转换数据: {len(atom_indices)} 个原子, 索引范围: [{atom_indices.min()}, {atom_indices.max()}]")
            
            # 转换原子类型为元素符号
            species = []
            for idx in atom_indices:
                idx = int(idx) % self.num_atom_types  # 使用 num_atom_types 而不是固定长度
                elem_symbol = IDX_TO_ELEMENT.get(idx, 'C')  # 默认使用C
                species.append(Element(elem_symbol))
            
            logger.debug(f"元素列表: {[str(s) for s in species]}")
            
            # 归一化坐标到合理范围
            coords = self._normalize_coordinates(coords)
            
            logger.debug(f"归一化后坐标范围: x=[{coords[:, 0].min():.2f}, {coords[:, 0].max():.2f}], "
                        f"y=[{coords[:, 1].min():.2f}, {coords[:, 1].max():.2f}], "
                        f"z=[{coords[:, 2].min():.2f}, {coords[:, 2].max():.2f}]")
            
            # 创建二维晶格
            lattice = self._create_2d_lattice(coords)
            
            # 将笛卡尔坐标转换为分数坐标
            frac_coords = lattice.get_fractional_coords(coords)
            
            # 处理分数坐标：将z方向的坐标集中在0.5附近（晶格中心）
            # 这样可以保持原子的相对位置，同时确保都在晶格内
            frac_coords[:, 2] = frac_coords[:, 2] - frac_coords[:, 2].mean() + 0.5
            
            # 确保xy方向的分数坐标在[0, 1)范围内
            frac_coords[:, 0] = frac_coords[:, 0] % 1.0
            frac_coords[:, 1] = frac_coords[:, 1] % 1.0
            # z方向已经调整过，确保在合理范围内
            frac_coords[:, 2] = np.clip(frac_coords[:, 2], 0.3, 0.7)
            
            # 创建结构
            structure = Structure(lattice, species, frac_coords)
            
            logger.debug(f"创建结构: {structure.formula}, {len(structure)} 原子")
            
            # 验证结构
            if self._validate_structure(structure):
                logger.info(f"成功创建有效结构: {structure.formula}")
                return structure
            else:
                logger.debug(f"结构验证失败: {structure.formula}")
                return None
                
        except Exception as e:
            logger.warning(f"转换结构时出错: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            return None
    
    def _normalize_coordinates(self, coords: np.ndarray) -> np.ndarray:
        """
        优化的坐标归一化算法，确保化学键长合理
        
        Args:
            coords: 原子坐标 [N, 3]
            
        Returns:
            归一化后的坐标
        """
        # 中心化
        coords = coords - coords.mean(axis=0)
        
        # 计算当前的距离统计
        if len(coords) > 1:
            distances = []
            for i in range(len(coords)):
                for j in range(i + 1, len(coords)):
                    d = np.linalg.norm(coords[i] - coords[j])
                    if d > 0:
                        distances.append(d)
            
            if distances:
                min_dist = min(distances)
                median_dist = np.median(distances)
                
                # 目标：最小距离在1.2-2.0Å范围（典型共价键长）
                target_min_dist = 1.5
                target_median_dist = 3.0
                
                # 基于最小距离的缩放
                if min_dist < target_min_dist:
                    scale = target_min_dist / min_dist * 1.1  # 增加10%余量
                elif median_dist < target_median_dist:
                    scale = target_median_dist / median_dist
                else:
                    scale = 1.0
                
                if scale != 1.0:
                    coords = coords * scale
                    logger.debug(f"坐标缩放: {scale:.2f}x, 最小距离: {min_dist:.2f}Å -> {min_dist*scale:.2f}Å")
        
        # 优化的二维材料z坐标处理
        z_coords = coords[:, 2]
        z_range = z_coords.max() - z_coords.min()
        
        if z_range > 0.5:
            # 如果z方向跨度过大，压缩但保持相对位置
            # 使用sigmoid函数平滑压缩
            z_normalized = (z_coords - z_coords.mean()) / (z_range / 2)  # 归一化到[-1, 1]
            z_compressed = np.tanh(z_normalized) * 0.5  # 压缩到[-0.5, 0.5]Å范围
            coords[:, 2] = z_compressed
            logger.debug(f"z坐标压缩: {z_range:.2f}Å -> {z_compressed.max()-z_compressed.min():.2f}Å")
        elif z_range > 0:
            # 轻微压缩
            coords[:, 2] = (z_coords - z_coords.mean()) * 0.3
        
        # 确保xy平面有合理的分布
        xy_coords = coords[:, :2]
        xy_range = xy_coords.max(axis=0) - xy_coords.min(axis=0)
        
        # 如果过于紧密，适当扩展
        if np.any(xy_range < 2.0):
            expand_factor = 2.0 / xy_range.min()
            coords[:, :2] = xy_coords * expand_factor
            logger.debug(f"xy平面扩展: {expand_factor:.2f}x")
        
        return coords
    
    def _create_2d_lattice(self, coords: np.ndarray) -> Lattice:
        """
        创建适合二维材料的晶格
        
        Args:
            coords: 原子坐标
        
        Returns:
            Lattice对象
        """
        # 计算xy平面的范围
        x_range = coords[:, 0].max() - coords[:, 0].min()
        y_range = coords[:, 1].max() - coords[:, 1].min()
        
        # 添加适当的边界
        padding = 2.0  # Å
        a = max(x_range + padding, 3.0)
        b = max(y_range + padding, 3.0)
        c = self.default_vacuum  # 真空层
        
        # 创建正交晶格
        lattice = Lattice.from_parameters(
            a=a, b=b, c=c,
            alpha=90, beta=90, gamma=90
        )
        
        return lattice
    
    def _validate_structure(self, structure: Structure) -> bool:
        """
        优化的结构验证机制（更智能的判断标准）
        
        Args:
            structure: Structure对象
        
        Returns:
            是否有效
        """
        try:
            # 1. 检查原子数（至少2个原子）
            if len(structure) < 2:
                logger.debug(f"验证失败: 原子数 {len(structure)} < 2")
                return False
            
            # 2. 检查键长分布（统计方法）
            distances = []
            for i in range(len(structure)):
                for j in range(i + 1, len(structure)):
                    dist = structure.get_distance(i, j)
                    distances.append(dist)
            
            if not distances:
                logger.debug("验证失败: 无法计算距离")
                return False
            
            min_dist = min(distances)
            median_dist = np.median(distances)
            
            # 最小键长检查：至少0.8Å（考虑氢键和弱相互作用）
            if min_dist < 0.8:
                logger.debug(f"验证失败: 最小键长 {min_dist:.2f}Å < 0.8Å（原子重叠）")
                return False
            
            # 最小键长不应过大（表示结构过于松散）
            if min_dist > 5.0:
                logger.debug(f"验证失败: 最小键长 {min_dist:.2f}Å > 5.0Å（结构过于松散）")
                return False
            
            # 中位数距离检查（合理的结构应该有合理的距离分布）
            if median_dist > 8.0:
                logger.debug(f"验证失败: 中位数距离 {median_dist:.2f}Å > 8.0Å")
                return False
            
            # 3. 检查二维特征（z方向分布）
            z_frac_coords = [site.frac_coords[2] for site in structure]
            z_frac_range = max(z_frac_coords) - min(z_frac_coords)
            
            # 更宽松的z范围限制
            if z_frac_range > 0.6:
                logger.debug(f"验证失败: z分数坐标范围 {z_frac_range:.2f} > 0.6（不是二维结构）")
                return False
            
            # 4. 检查元素合理性（避免全是同一种元素）
            species_set = set([str(site.specie) for site in structure])
            if len(species_set) == 1 and len(structure) > 8:
                # 如果只有一种元素且原子数很多，可能不太合理
                logger.debug(f"警告: 单一元素 {species_set} 的大型结构")
                # 不拒绝，只是警告
            
            # 5. 检查近邻数量（每个原子应该有合理的近邻数）
            neighbor_counts = []
            for i in range(len(structure)):
                count = 0
                for j in range(len(structure)):
                    if i != j:
                        dist = structure.get_distance(i, j)
                        if dist < 3.5:  # 3.5Å内算作近邻
                            count += 1
                neighbor_counts.append(count)
            
            avg_neighbors = np.mean(neighbor_counts)
            if avg_neighbors < 1:
                logger.debug(f"验证失败: 平均近邻数 {avg_neighbors:.1f} < 1（结构过于孤立）")
                return False
            
            logger.debug(
                f"验证成功: {len(structure)}原子, "
                f"键长=[{min_dist:.2f}, {median_dist:.2f}]Å, "
                f"z范围={z_frac_range:.2f}, "
                f"平均近邻={avg_neighbors:.1f}"
            )
            return True
            
        except Exception as e:
            logger.debug(f"验证异常: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            return False
    
    def optimize_structure(self, structure: Structure,
                          target_delta_g: float = 0.0) -> Structure:
        """
        优化生成的结构（后处理）
        
        包括：
        1. 调整晶格参数以符合二维材料特征
        2. 优化原子间距
        3. 确保结构对称性和稳定性
        
        Args:
            structure: 输入结构
            target_delta_g: 目标ΔG_H值（暂未使用）
        
        Returns:
            优化后的结构
        """
        try:
            # 1. 分析当前结构
            coords = structure.cart_coords
            species = structure.species
            
            # 2. 优化原子位置（移除过近的原子）
            optimized_coords = []
            optimized_species = []
            
            for i, (coord, spec) in enumerate(zip(coords, species)):
                # 检查是否与已有原子过近
                too_close = False
                for opt_coord in optimized_coords:
                    dist = np.linalg.norm(coord - opt_coord)
                    if dist < 1.0:  # 1.0Å阈值
                        too_close = True
                        break
                
                if not too_close:
                    optimized_coords.append(coord)
                    optimized_species.append(spec)
                else:
                    logger.debug(f"移除过近的原子 {i}: {spec}")
            
            # 如果移除过多原子，返回原始结构
            if len(optimized_coords) < max(2, len(coords) * 0.5):
                logger.debug("优化导致原子过少，保留原始结构")
                optimized_coords = coords
                optimized_species = species
            
            optimized_coords = np.array(optimized_coords)
            
            # 3. 重新计算晶格参数
            # xy平面：根据原子分布
            xy_coords = optimized_coords[:, :2]
            xy_min = xy_coords.min(axis=0)
            xy_max = xy_coords.max(axis=0)
            xy_range = xy_max - xy_min
            
            # 添加适当的边界（3.0Å padding）
            a = max(xy_range[0] + 3.0, 4.0)
            b = max(xy_range[1] + 3.0, 4.0)
            c = self.default_vacuum
            
            # 4. 创建优化后的晶格
            new_lattice = Lattice.from_parameters(
                a=a, b=b, c=c,
                alpha=90, beta=90, gamma=90
            )
            
            # 5. 转换为分数坐标
            frac_coords = new_lattice.get_fractional_coords(optimized_coords)
            
            # 确保分数坐标在有效范围内
            frac_coords[:, :2] = frac_coords[:, :2] % 1.0  # xy循环
            frac_coords[:, 2] = np.clip(frac_coords[:, 2], 0.3, 0.7)  # z居中
            
            # 6. 创建优化后的结构
            optimized = Structure(new_lattice, optimized_species, frac_coords)
            
            logger.debug(f"结构优化: {len(structure)}原子 -> {len(optimized)}原子")
            
            return optimized
            
        except Exception as e:
            logger.warning(f"结构优化失败: {e}，返回原始结构")
            return structure


class BatchStructureGenerator:
    """批量结构生成器"""
    
    def __init__(self, generator: StructureGenerator):
        self.generator = generator
    
    def generate_diverse_structures(self,
                                   num_structures: int = 100,
                                   delta_g_range: Tuple[float, float] = (-0.2, 0.2),
                                   stability_range: Tuple[float, float] = (0.6, 1.0),
                                   synthesizability_range: Tuple[float, float] = (0.5, 1.0),
                                   device: str = 'cpu') -> List[Dict]:
        """
        生成多样化的结构集合
        
        Args:
            num_structures: 总结构数
            delta_g_range: ΔG_H范围
            stability_range: 稳定性范围
            synthesizability_range: 可合成性范围
            device: 计算设备
        
        Returns:
            结构和属性的列表
        """
        results = []
        
        for i in range(num_structures):
            # 随机采样目标属性
            target_delta_g = np.random.uniform(*delta_g_range)
            target_stability = np.random.uniform(*stability_range)
            target_synth = np.random.uniform(*synthesizability_range)
            
            try:
                structures = self.generator.generate_structures(
                    num_structures=1,
                    target_delta_g=target_delta_g,
                    target_stability=target_stability,
                    target_synthesizability=target_synth,
                    device=device
                )
                
                if structures:
                    results.append({
                        'structure': structures[0],
                        'target_delta_g': target_delta_g,
                        'target_stability': target_stability,
                        'target_synthesizability': target_synth
                    })
                    
            except Exception as e:
                logger.warning(f"生成结构 {i+1} 时出错: {e}")
                continue
        
        return results


def create_structure_from_template(template: Structure,
                                  modifications: Dict) -> Structure:
    """
    基于模板创建新结构
    
    Args:
        template: 模板结构
        modifications: 修改参数
    
    Returns:
        新结构
    """
    new_species = template.species.copy()
    new_coords = template.frac_coords.copy()
    new_lattice = template.lattice
    
    # 应用修改
    if 'scale' in modifications:
        scale = modifications['scale']
        new_lattice = Lattice.from_parameters(
            a=template.lattice.a * scale,
            b=template.lattice.b * scale,
            c=template.lattice.c,
            alpha=template.lattice.alpha,
            beta=template.lattice.beta,
            gamma=template.lattice.gamma
        )
    
    if 'substitute' in modifications:
        for old_elem, new_elem in modifications['substitute'].items():
            new_species = [Element(new_elem) if str(s) == old_elem else s 
                          for s in new_species]
    
    return Structure(new_lattice, new_species, new_coords)


if __name__ == "__main__":
    print("测试结构生成器...")
    
    # 创建模型
    from diffusion_model import ConditionalDiffusionModel
    
    diffusion = ConditionalDiffusionModel(
        num_atom_types=NUM_ATOM_TYPES + 1,  # 使用统一的原子类型数量
        hidden_dim=64,
        num_blocks=2,
        num_timesteps=50
    )
    
    generator = StructureGenerator(diffusion, num_atom_types=NUM_ATOM_TYPES + 1)
    
    # 测试生成
    structures = generator.generate_structures(
        num_structures=3,
        num_atoms_range=(4, 8),
        target_delta_g=0.0,
        target_stability=0.8,
        target_synthesizability=0.9
    )
    
    for i, struct in enumerate(structures):
        print(f"结构 {i+1}: {struct.formula}, {len(struct)} 原子")

