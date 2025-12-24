"""
结果可视化模块
生成ΔG_H分布图、稳定性曲线、生成结构图等
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import matplotlib.patheffects as path_effects
matplotlib.use('Agg')  # 非交互式后端
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 设置风格
plt.style.use('seaborn-v0_8-whitegrid')


def plot_loss_curve(train_losses: List[float],
                    val_losses: Optional[List[float]] = None,
                    save_path: str = "results/loss_curve.png",
                    title: str = "Training Loss Curve"):
    """
    绘制损失曲线
    
    Args:
        train_losses: 训练损失列表
        val_losses: 验证损失列表（可选）
        save_path: 保存路径
        title: 图表标题
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    epochs = range(1, len(train_losses) + 1)
    ax.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
    
    if val_losses:
        ax.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    # 标注最低点
    min_idx = np.argmin(train_losses)
    ax.annotate(f'Min: {train_losses[min_idx]:.4f}',
                xy=(min_idx + 1, train_losses[min_idx]),
                xytext=(min_idx + 1 + len(epochs) * 0.1, train_losses[min_idx] + 0.1),
                arrowprops=dict(arrowstyle='->', color='blue'),
                fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"损失曲线已保存至: {save_path}")


def plot_her_performance(delta_g_values: List[float],
                         labels: Optional[List[str]] = None,
                         save_path: str = "results/her_performance.png",
                         title: str = "HER Catalytic Activity (ΔG_H Distribution)"):
    """
    绘制HER催化活性分布图（优化版，含KDE曲线）
    
    Args:
        delta_g_values: ΔG_H值列表
        labels: 材料标签（可选）
        save_path: 保存路径
        title: 图表标题
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # 使用更专业的配色方案
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), facecolor='white')
    
    delta_g_array = np.array(delta_g_values)
    
    # 左图：直方图 + KDE曲线
    ax1 = axes[0]
    
    # 绘制直方图
    n, bins, patches = ax1.hist(delta_g_values, bins=25, density=True,
                                edgecolor='white', alpha=0.75, linewidth=1.5)
    
    # 根据ΔG_H值使用渐变着色
    cmap = plt.cm.RdYlGn_r  # 红黄绿反转（中心为绿）
    norm = plt.matplotlib.colors.Normalize(vmin=-0.3, vmax=0.3)
    for i, patch in enumerate(patches):
        bin_center = (bins[i] + bins[i+1]) / 2
        color = cmap(norm(bin_center))
        patch.set_facecolor(color)
    
    # 添加KDE曲线（核密度估计）
    try:
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(delta_g_array)
        x_range = np.linspace(delta_g_array.min() - 0.1, delta_g_array.max() + 0.1, 200)
        kde_values = kde(x_range)
        ax1.plot(x_range, kde_values, 'navy', linewidth=3, label='KDE', alpha=0.8)
        ax1.fill_between(x_range, kde_values, alpha=0.2, color='navy')
    except:
        logger.warning("无法计算KDE，跳过")
    
    # 标注优秀区域
    ax1.axvline(x=0, color='darkgreen', linestyle='--', linewidth=2.5, 
               label='Optimal (ΔG_H=0)', alpha=0.8)
    ax1.axvspan(-0.1, 0.1, alpha=0.25, color='green', label='Excellent (|ΔG_H|<0.1 eV)')
    ax1.axvspan(-0.2, -0.1, alpha=0.15, color='yellow')
    ax1.axvspan(0.1, 0.2, alpha=0.15, color='yellow')
    
    ax1.set_xlabel('ΔG_H (eV)', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Density', fontsize=13, fontweight='bold')
    ax1.set_title('ΔG_H Distribution with KDE', fontsize=14, fontweight='bold', pad=15)
    ax1.legend(fontsize=10, loc='upper right', framealpha=0.95)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    ax1.set_axisbelow(True)
    
    # 右图：散点图（带渐变色）
    ax2 = axes[1]
    x = np.arange(len(delta_g_values))
    
    # 使用连续色图
    abs_delta_g = np.abs(delta_g_values)
    scatter = ax2.scatter(x, delta_g_values, c=abs_delta_g, s=80, 
                         cmap='RdYlGn_r', alpha=0.8, edgecolors='black', 
                         linewidth=1.5, vmin=0, vmax=0.3)
    
    # 添加颜色条
    cbar = plt.colorbar(scatter, ax=ax2)
    cbar.set_label('|ΔG_H| (eV)', fontsize=11, fontweight='bold')
    
    # 参考线
    ax2.axhline(y=0, color='darkgreen', linestyle='--', linewidth=2.5, alpha=0.8)
    ax2.axhspan(-0.1, 0.1, alpha=0.25, color='green')
    ax2.axhspan(-0.2, -0.1, alpha=0.15, color='yellow')
    ax2.axhspan(0.1, 0.2, alpha=0.15, color='yellow')
    
    ax2.set_xlabel('Material Index', fontsize=13, fontweight='bold')
    ax2.set_ylabel('ΔG_H (eV)', fontsize=13, fontweight='bold')
    ax2.set_title('Individual Material Performance', fontsize=14, fontweight='bold', pad=15)
    ax2.grid(axis='both', alpha=0.3, linestyle='--')
    ax2.set_axisbelow(True)
    
    # 统计信息（优化展示）
    mean_dg = np.mean(delta_g_values)
    std_dg = np.std(delta_g_values)
    median_dg = np.median(delta_g_values)
    optimal_count = sum(1 for v in delta_g_values if abs(v) < 0.1)
    good_count = sum(1 for v in delta_g_values if abs(v) < 0.2)
    
    # 计算百分位数
    p25 = np.percentile(np.abs(delta_g_values), 25)
    p50 = np.percentile(np.abs(delta_g_values), 50)
    p75 = np.percentile(np.abs(delta_g_values), 75)
    
    stats_text = (f'Mean: {mean_dg:.3f} eV\n'
                 f'Median: {median_dg:.3f} eV\n'
                 f'Std: {std_dg:.3f} eV\n'
                 f'Optimal (<0.1): {optimal_count}/{len(delta_g_values)} ({100*optimal_count/len(delta_g_values):.1f}%)\n'
                 f'Good (<0.2): {good_count}/{len(delta_g_values)} ({100*good_count/len(delta_g_values):.1f}%)\n'
                 f'|ΔG_H| Percentiles:\n'
                 f'  25%: {p25:.3f} eV\n'
                 f'  50%: {p50:.3f} eV\n'
                 f'  75%: {p75:.3f} eV')
    
    ax2.text(0.02, 0.98, stats_text, transform=ax2.transAxes, fontsize=9,
             verticalalignment='top', horizontalalignment='left',
             bbox=dict(boxstyle='round,pad=0.6', facecolor='lightblue', 
                      alpha=0.9, edgecolor='steelblue', linewidth=2))
    
    plt.suptitle(title, fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    logger.info(f"HER性能图已保存至: {save_path}")


def plot_stability_curve(formation_energies: List[float],
                         stability_scores: List[float],
                         synthesizability: Optional[List[float]] = None,
                         save_path: str = "results/stability_curve.png",
                         title: str = "Material Stability and Synthesizability"):
    """
    绘制稳定性与可合成性曲线
    
    Args:
        formation_energies: 形成能列表
        stability_scores: 稳定性分数列表
        synthesizability: 可合成性分数列表（可选）
        save_path: 保存路径
        title: 图表标题
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    fig, axes = plt.subplots(1, 3 if synthesizability else 2, figsize=(15 if synthesizability else 12, 5))
    
    x = range(len(formation_energies))
    
    # 形成能分布
    ax1 = axes[0]
    colors = ['green' if e < 0 else 'red' for e in formation_energies]
    ax1.bar(x, formation_energies, color=colors, alpha=0.7, edgecolor='black')
    ax1.axhline(y=0, color='black', linestyle='--', linewidth=2)
    ax1.set_xlabel('Material Index', fontsize=12)
    ax1.set_ylabel('Formation Energy (eV/atom)', fontsize=12)
    ax1.set_title('Formation Energy', fontsize=13, fontweight='bold')
    
    stable_count = sum(1 for e in formation_energies if e < 0)
    ax1.text(0.95, 0.95, f'Stable: {stable_count}/{len(formation_energies)}',
             transform=ax1.transAxes, fontsize=10,
             verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # 稳定性分数
    ax2 = axes[1]
    colors = ['green' if s > 0.7 else 'yellow' if s > 0.5 else 'red' for s in stability_scores]
    ax2.scatter(x, stability_scores, c=colors, s=60, alpha=0.7, edgecolors='black')
    ax2.axhline(y=0.7, color='green', linestyle='--', linewidth=1, label='Good threshold')
    ax2.axhline(y=0.5, color='orange', linestyle='--', linewidth=1, label='Fair threshold')
    ax2.set_xlabel('Material Index', fontsize=12)
    ax2.set_ylabel('Stability Score', fontsize=12)
    ax2.set_title('Stability Score', fontsize=13, fontweight='bold')
    ax2.set_ylim(0, 1)
    ax2.legend(fontsize=9)
    
    # 可合成性（如果提供）
    if synthesizability:
        ax3 = axes[2]
        colors = ['green' if s > 0.7 else 'yellow' if s > 0.5 else 'red' for s in synthesizability]
        ax3.scatter(x, synthesizability, c=colors, s=60, alpha=0.7, edgecolors='black')
        ax3.axhline(y=0.7, color='green', linestyle='--', linewidth=1, label='Good threshold')
        ax3.axhline(y=0.5, color='orange', linestyle='--', linewidth=1, label='Fair threshold')
        ax3.set_xlabel('Material Index', fontsize=12)
        ax3.set_ylabel('Synthesizability Score', fontsize=12)
        ax3.set_title('Synthesizability', fontsize=13, fontweight='bold')
        ax3.set_ylim(0, 1)
        ax3.legend(fontsize=9)
    
    plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"稳定性曲线已保存至: {save_path}")


def plot_generated_structures(structures_info: List[Dict],
                              save_path: str = "results/generated_structures.png",
                              max_show: int = 9):
    """
    绘制生成的结构信息摘要图（优化版）
    
    Args:
        structures_info: 结构信息列表
        save_path: 保存路径
        max_show: 最多显示数量
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    n = min(len(structures_info), max_show)
    rows = int(np.ceil(n / 3))
    
    # 使用更大的画布和更好的布局
    fig, axes = plt.subplots(rows, 3, figsize=(16, 5.5 * rows), facecolor='white')
    if rows == 1:
        axes = axes.reshape(1, -1)
    
    # 使用专业的渐变色映射
    cmap = plt.cm.RdYlGn  # 红-黄-绿渐变
    
    for i in range(n):
        row, col = i // 3, i % 3
        ax = axes[row, col]
        
        info = structures_info[i]
        
        # 获取属性值
        properties = ['Synth-\nability', 'Stability', 'HER\nActivity']
        values = [
            info.get('synthesizability', 0.5),
            info.get('stability_score', 0.5),
            info.get('her_score', 0.5)
        ]
        
        # 使用渐变色
        colors = [cmap(v) for v in values]
        
        # 创建水平条形图
        bars = ax.barh(properties, values, color=colors, alpha=0.85, 
                      edgecolor='darkgray', linewidth=1.5)
        
        # 设置范围和网格
        ax.set_xlim(0, 1.05)
        ax.grid(axis='x', alpha=0.3, linestyle='--', linewidth=0.8)
        ax.set_axisbelow(True)
        
        # 优化标题显示
        formula = info.get('formula', f'Material {i+1}')
        delta_g = info.get('delta_g', 0)
        overall_score = info.get('overall_score', np.mean(values))
        
        title_text = f"{formula}\nΔG_H: {delta_g:.3f} eV | Score: {overall_score:.2f}"
        ax.set_title(title_text, fontsize=11, fontweight='bold', 
                    pad=12, bbox=dict(boxstyle='round,pad=0.5', 
                    facecolor='lightblue', alpha=0.3, edgecolor='steelblue'))
        
        # 添加参考线
        ax.axvline(x=0.7, color='green', linestyle='--', alpha=0.4, linewidth=1.5, label='Good')
        ax.axvline(x=0.5, color='orange', linestyle='--', alpha=0.4, linewidth=1.5, label='Fair')
        
        # 在条形内部添加数值标签（带阴影效果）
        for bar, val, prop in zip(bars, values, properties):
            # 决定文本颜色（深色或浅色背景）
            text_color = 'white' if val > 0.5 else 'black'
            x_pos = val / 2 if val > 0.15 else val + 0.05
            
            text = ax.text(x_pos, bar.get_y() + bar.get_height()/2,
                          f'{val:.2f}', va='center', ha='center',
                          fontsize=10, fontweight='bold', color=text_color)
            # 添加文本阴影
            text.set_path_effects([
                path_effects.withStroke(linewidth=3, foreground='black', alpha=0.3)
            ])
        
        # 只在第一个子图显示图例
        if i == 0:
            ax.legend(loc='lower right', fontsize=8, framealpha=0.9)
        
        # 美化刻度
        ax.tick_params(axis='both', which='major', labelsize=9)
    
    # 隐藏多余的子图
    for i in range(n, rows * 3):
        row, col = i // 3, i % 3
        axes[row, col].axis('off')
    
    # 优化总标题
    plt.suptitle('Generated Material Structures Summary', 
                fontsize=16, fontweight='bold', y=1.0,
                bbox=dict(boxstyle='round,pad=0.8', facecolor='lightgray', alpha=0.3))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    logger.info(f"结构摘要图已保存至: {save_path}")


def plot_comparison_table(baseline_results: Dict,
                          our_results: Dict,
                          save_path: str = "results/comparison_table.png"):
    """
    绘制与baseline的对比表（优化版，含可视化条形图和性能提升）
    
    Args:
        baseline_results: Baseline结果
        our_results: 我们的结果
        save_path: 保存路径
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # 创建更大的画布
    fig = plt.figure(figsize=(14, 7), facecolor='white')
    
    # 上半部分：表格
    ax_table = plt.subplot2grid((2, 1), (0, 0))
    ax_table.axis('off')
    
    # 获取数值
    baseline_delta_g = baseline_results.get('avg_delta_g', 0)
    baseline_stability = baseline_results.get('stability', 0)
    baseline_synth = baseline_results.get('synthesis_rate', 0)
    
    our_delta_g = our_results.get('avg_delta_g', 0)
    our_stability = our_results.get('stability', 0)
    our_synth = our_results.get('synthesis_rate', 0)
    
    # 计算改进百分比
    # ΔG：越低越好，所以是负增长
    delta_g_improve = (baseline_delta_g - our_delta_g) / baseline_delta_g * 100 if baseline_delta_g > 0 else 0
    stability_improve = (our_stability - baseline_stability) / baseline_stability * 100 if baseline_stability > 0 else 0
    synth_improve = (our_synth - baseline_synth) / baseline_synth * 100 if baseline_synth > 0 else 0
    
    # 表格数据
    columns = ['Method', 'Avg |ΔG_H| (eV)', 'Stability Score', 'Synthesis Rate', 'Overall']
    
    baseline_row = [
        'Baseline',
        f"{baseline_delta_g:.3f}",
        f"{baseline_stability:.3f}",
        f"{baseline_synth:.1%}",
        '-'
    ]
    
    our_row = [
        'Ours (Optimized)',
        f"{our_delta_g:.3f}",
        f"{our_stability:.3f}",
        f"{our_synth:.1%}",
        '✓'
    ]
    
    improvement_row = [
        'Improvement',
        f"{delta_g_improve:+.1f}%",
        f"{stability_improve:+.1f}%",
        f"{synth_improve:+.1f}%",
        f"{np.mean([delta_g_improve, stability_improve, synth_improve]):.1f}%"
    ]
    
    # 创建表格
    table = ax_table.table(
        cellText=[baseline_row, our_row, improvement_row],
        colLabels=columns,
        cellLoc='center',
        loc='center',
        colWidths=[0.20, 0.20, 0.20, 0.20, 0.15]
    )
    
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.2)
    
    # 优化表格样式
    # 标题行
    for i in range(len(columns)):
        cell = table[(0, i)]
        cell.set_facecolor('#2E7D32')
        cell.set_text_props(weight='bold', color='white', size=12)
        cell.set_edgecolor('white')
        cell.set_linewidth(2)
    
    # Baseline行
    for i in range(len(columns)):
        cell = table[(1, i)]
        cell.set_facecolor('#E8F5E9')
        cell.set_edgecolor('#A5D6A7')
        cell.set_linewidth(1.5)
    
    # Ours行
    for i in range(len(columns)):
        cell = table[(2, i)]
        cell.set_facecolor('#C8E6C9')
        cell.set_text_props(weight='bold')
        cell.set_edgecolor('#66BB6A')
        cell.set_linewidth(1.5)
    
    # Improvement行
    for i in range(len(columns)):
        cell = table[(3, i)]
        if i == 0:
            cell.set_facecolor('#FFF9C4')
            cell.set_text_props(weight='bold', style='italic')
        else:
            # 根据改进值着色
            if i == 1:  # ΔG improvement
                improvement = delta_g_improve
            elif i == 2:  # Stability improvement
                improvement = stability_improve
            elif i == 3:  # Synth improvement
                improvement = synth_improve
            else:
                improvement = np.mean([delta_g_improve, stability_improve, synth_improve])
            
            if improvement > 10:
                cell.set_facecolor('#81C784')
                cell.set_text_props(color='darkgreen', weight='bold')
            elif improvement > 0:
                cell.set_facecolor('#AED581')
                cell.set_text_props(color='green', weight='bold')
            else:
                cell.set_facecolor('#FFCC80')
                cell.set_text_props(color='darkorange', weight='bold')
        cell.set_edgecolor('#FBC02D')
        cell.set_linewidth(1.5)
    
    # 下半部分：可视化条形图
    ax_bars = plt.subplot2grid((2, 1), (1, 0))
    
    metrics = ['|ΔG_H| (Lower Better)', 'Stability (Higher Better)', 'Synth. Rate (Higher Better)']
    baseline_values = [baseline_delta_g, baseline_stability, baseline_synth]
    our_values = [our_delta_g, our_stability, our_synth]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    # 归一化显示（为了更好的可视化）
    baseline_norm = [baseline_delta_g / 0.3, baseline_stability, baseline_synth]
    our_norm = [our_delta_g / 0.3, our_stability, our_synth]
    
    bars1 = ax_bars.bar(x - width/2, baseline_norm, width, label='Baseline',
                       color='#90CAF9', edgecolor='#1976D2', linewidth=2, alpha=0.85)
    bars2 = ax_bars.bar(x + width/2, our_norm, width, label='Ours (Optimized)',
                       color='#66BB6A', edgecolor='#2E7D32', linewidth=2, alpha=0.85)
    
    # 添加数值标签
    def add_value_labels(bars, values):
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax_bars.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                        f'{val:.3f}' if val < 1 else f'{val:.1%}',
                        ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    add_value_labels(bars1, baseline_values)
    add_value_labels(bars2, our_values)
    
    ax_bars.set_ylabel('Normalized Score', fontsize=12, fontweight='bold')
    ax_bars.set_title('Performance Metrics Comparison', fontsize=13, fontweight='bold', pad=10)
    ax_bars.set_xticks(x)
    ax_bars.set_xticklabels(metrics, fontsize=10)
    ax_bars.legend(fontsize=11, loc='upper right', framealpha=0.95)
    ax_bars.set_ylim(0, 1.15)
    ax_bars.grid(axis='y', alpha=0.3, linestyle='--')
    ax_bars.set_axisbelow(True)
    
    # 总标题
    fig.suptitle('Performance Comparison with Baseline Methods', 
                fontsize=16, fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    logger.info(f"对比表已保存至: {save_path}")


def plot_training_metrics(metrics_history: Dict[str, List[float]],
                          save_path: str = "results/training_metrics.png"):
    """
    绘制训练过程中的各项指标
    
    Args:
        metrics_history: 指标历史记录
        save_path: 保存路径
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    n_metrics = len(metrics_history)
    fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 4))
    
    if n_metrics == 1:
        axes = [axes]
    
    colors = plt.cm.Set2(np.linspace(0, 1, n_metrics))
    
    for ax, (name, values), color in zip(axes, metrics_history.items(), colors):
        epochs = range(1, len(values) + 1)
        ax.plot(epochs, values, color=color, linewidth=2, marker='o', markersize=3)
        ax.set_xlabel('Epoch', fontsize=11)
        ax.set_ylabel(name, fontsize=11)
        ax.set_title(name, fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # 标注最终值
        ax.annotate(f'{values[-1]:.4f}', xy=(len(values), values[-1]),
                   xytext=(5, 5), textcoords='offset points', fontsize=9)
    
    plt.suptitle('Training Metrics Over Time', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"训练指标图已保存至: {save_path}")


def plot_material_quality_3d(structures_info: List[Dict],
                            save_path: str = "results/quality_3d.png"):
    """
    绘制材料质量3D散点图
    
    Args:
        structures_info: 结构信息列表
        save_path: 保存路径
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    from mpl_toolkits.mplot3d import Axes3D
    
    fig = plt.figure(figsize=(14, 6), facecolor='white')
    
    # 提取数据
    delta_g = [abs(info.get('delta_g', 0)) for info in structures_info]
    stability = [info.get('stability_score', 0) for info in structures_info]
    synth = [info.get('synthesizability', 0) for info in structures_info]
    formulas = [info.get('formula', f'Mat{i}') for i, info in enumerate(structures_info)]
    
    # 左图：3D散点图
    ax1 = fig.add_subplot(121, projection='3d')
    
    # 综合评分着色
    scores = [info.get('overall_score', 0.5) for info in structures_info]
    scatter = ax1.scatter(delta_g, stability, synth, c=scores, s=100,
                         cmap='RdYlGn', alpha=0.8, edgecolors='black', linewidth=1.5)
    
    ax1.set_xlabel('|ΔG_H| (eV)', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Stability', fontsize=11, fontweight='bold')
    ax1.set_zlabel('Synthesizability', fontsize=11, fontweight='bold')
    ax1.set_title('3D Material Quality Space', fontsize=13, fontweight='bold', pad=15)
    
    # 添加理想区域标记
    ax1.plot([0, 0], [0.7, 1], [0.7, 1], 'g--', linewidth=2, alpha=0.5, label='Ideal Region')
    
    cbar = plt.colorbar(scatter, ax=ax1, pad=0.1, shrink=0.8)
    cbar.set_label('Overall Score', fontsize=10, fontweight='bold')
    
    ax1.legend(fontsize=9)
    
    # 右图：2D Pareto前沿
    ax2 = fig.add_subplot(122)
    
    # 计算Pareto前沿（这里简化为优秀材料）
    pareto_mask = [(abs(info.get('delta_g', 1)) < 0.15 and 
                   info.get('stability_score', 0) > 0.6 and
                   info.get('synthesizability', 0) > 0.6) 
                  for info in structures_info]
    
    # 绘制所有点
    scatter2 = ax2.scatter([abs(d) for d in delta_g], stability, 
                          c=synth, s=80, cmap='viridis', alpha=0.6,
                          edgecolors='gray', linewidth=1)
    
    # 标记Pareto前沿点
    pareto_delta_g = [abs(delta_g[i]) for i in range(len(delta_g)) if pareto_mask[i]]
    pareto_stability = [stability[i] for i in range(len(stability)) if pareto_mask[i]]
    
    ax2.scatter(pareto_delta_g, pareto_stability, s=200, 
               facecolors='none', edgecolors='red', linewidth=3,
               label='High-Quality Materials', marker='o')
    
    # 理想区域
    ax2.axvspan(0, 0.1, alpha=0.15, color='green', label='Excellent HER')
    ax2.axhline(y=0.7, color='blue', linestyle='--', alpha=0.4, linewidth=2, label='Good Stability')
    
    ax2.set_xlabel('|ΔG_H| (eV)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Stability Score', fontsize=12, fontweight='bold')
    ax2.set_title('Pareto Front Analysis\n(Color: Synthesizability)', 
                 fontsize=13, fontweight='bold', pad=15)
    ax2.legend(fontsize=9, loc='lower right')
    ax2.grid(alpha=0.3, linestyle='--')
    ax2.set_axisbelow(True)
    
    cbar2 = plt.colorbar(scatter2, ax=ax2)
    cbar2.set_label('Synthesizability', fontsize=10, fontweight='bold')
    
    # 标注顶级材料
    top_indices = sorted(range(len(structures_info)), 
                        key=lambda i: structures_info[i].get('overall_score', 0), 
                        reverse=True)[:3]
    
    for idx in top_indices:
        ax2.annotate(formulas[idx], 
                    xy=(abs(delta_g[idx]), stability[idx]),
                    xytext=(10, 10), textcoords='offset points',
                    fontsize=8, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
                    arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0', lw=1.5))
    
    plt.suptitle('Material Quality Distribution and Pareto Analysis', 
                fontsize=15, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    logger.info(f"质量分布图已保存至: {save_path}")


def plot_property_heatmap(structures_info: List[Dict],
                         save_path: str = "results/property_heatmap.png"):
    """
    绘制材料属性热力图
    
    Args:
        structures_info: 结构信息列表
        save_path: 保存路径
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    if len(structures_info) == 0:
        logger.warning("无结构信息，跳过热力图")
        return
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), facecolor='white')
    
    # 准备数据矩阵
    properties = ['|ΔG_H|', 'Stability', 'Synthesizability', 'Overall']
    data_matrix = []
    formulas = []
    
    for info in structures_info[:20]:  # 最多显示20个
        formulas.append(info.get('formula', 'Unknown')[:15])  # 限制长度
        data_matrix.append([
            abs(info.get('delta_g', 0)),
            info.get('stability_score', 0),
            info.get('synthesizability', 0),
            info.get('overall_score', 0.5)
        ])
    
    data_matrix = np.array(data_matrix).T
    
    # 归一化每行到[0, 1]
    data_normalized = data_matrix.copy()
    for i in range(len(data_normalized)):
        row_min = data_normalized[i].min()
        row_max = data_normalized[i].max()
        if row_max > row_min:
            data_normalized[i] = (data_normalized[i] - row_min) / (row_max - row_min)
    
    # 左图：原始值热力图
    im1 = ax1.imshow(data_matrix, cmap='YlGnBu', aspect='auto')
    ax1.set_xticks(np.arange(len(formulas)))
    ax1.set_yticks(np.arange(len(properties)))
    ax1.set_xticklabels(formulas, rotation=45, ha='right', fontsize=8)
    ax1.set_yticklabels(properties, fontsize=11, fontweight='bold')
    ax1.set_title('Material Properties (Actual Values)', fontsize=13, fontweight='bold', pad=15)
    
    # 添加数值标注
    for i in range(len(properties)):
        for j in range(len(formulas)):
            text = ax1.text(j, i, f'{data_matrix[i, j]:.2f}',
                          ha="center", va="center", color="black", fontsize=7)
    
    cbar1 = plt.colorbar(im1, ax=ax1)
    cbar1.set_label('Value', fontsize=10, fontweight='bold')
    
    # 右图：归一化热力图
    im2 = ax2.imshow(data_normalized, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
    ax2.set_xticks(np.arange(len(formulas)))
    ax2.set_yticks(np.arange(len(properties)))
    ax2.set_xticklabels(formulas, rotation=45, ha='right', fontsize=8)
    ax2.set_yticklabels(properties, fontsize=11, fontweight='bold')
    ax2.set_title('Material Properties (Normalized)', fontsize=13, fontweight='bold', pad=15)
    
    # 添加归一化数值
    for i in range(len(properties)):
        for j in range(len(formulas)):
            text = ax2.text(j, i, f'{data_normalized[i, j]:.2f}',
                          ha="center", va="center", color="black", fontsize=7)
    
    cbar2 = plt.colorbar(im2, ax=ax2)
    cbar2.set_label('Normalized Score', fontsize=10, fontweight='bold')
    
    plt.suptitle('Material Property Heatmap Comparison', fontsize=15, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    logger.info(f"属性热力图已保存至: {save_path}")


def generate_all_plots(results: Dict, save_dir: str = "results"):
    """
    生成所有可视化图表
    
    Args:
        results: 包含所有结果的字典
        save_dir: 保存目录
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # 损失曲线
    if 'train_losses' in results:
        plot_loss_curve(
            results['train_losses'],
            results.get('val_losses'),
            os.path.join(save_dir, 'loss_curve.png')
        )
    
    # HER性能图
    if 'delta_g_values' in results:
        plot_her_performance(
            results['delta_g_values'],
            results.get('material_labels'),
            os.path.join(save_dir, 'her_performance.png')
        )
    
    # 稳定性曲线
    if 'formation_energies' in results and 'stability_scores' in results:
        plot_stability_curve(
            results['formation_energies'],
            results['stability_scores'],
            results.get('synthesizability'),
            os.path.join(save_dir, 'stability_curve.png')
        )
    
    # 生成结构图
    if 'structures_info' in results:
        plot_generated_structures(
            results['structures_info'],
            os.path.join(save_dir, 'generated_structures.png')
        )
        
        # 新增：质量分布图
        plot_material_quality_3d(
            results['structures_info'],
            os.path.join(save_dir, 'quality_3d.png')
        )
        
        # 新增：属性热力图
        plot_property_heatmap(
            results['structures_info'],
            os.path.join(save_dir, 'property_heatmap.png')
        )
    
    logger.info(f"所有可视化图表已保存至: {save_dir}")


if __name__ == "__main__":
    print("测试可视化模块...")
    
    # 生成测试数据
    np.random.seed(42)
    
    # 测试损失曲线
    train_losses = [1.0 - 0.8 * (1 - np.exp(-i/10)) + np.random.normal(0, 0.02) 
                    for i in range(50)]
    val_losses = [1.0 - 0.7 * (1 - np.exp(-i/10)) + np.random.normal(0, 0.03) 
                  for i in range(50)]
    plot_loss_curve(train_losses, val_losses)
    
    # 测试HER性能图
    delta_g_values = np.random.normal(0, 0.15, 30).tolist()
    plot_her_performance(delta_g_values)
    
    # 测试稳定性曲线
    formation_energies = np.random.uniform(-0.5, 0.3, 20).tolist()
    stability_scores = np.random.uniform(0.3, 1.0, 20).tolist()
    synthesizability = np.random.uniform(0.4, 1.0, 20).tolist()
    plot_stability_curve(formation_energies, stability_scores, synthesizability)
    
    # 测试结构摘要图
    structures_info = [
        {'formula': 'MoS2', 'delta_g': 0.05, 'her_score': 0.9, 
         'stability_score': 0.85, 'synthesizability': 0.95},
        {'formula': 'WS2', 'delta_g': 0.08, 'her_score': 0.85, 
         'stability_score': 0.8, 'synthesizability': 0.9},
        {'formula': 'MoSe2', 'delta_g': -0.03, 'her_score': 0.92, 
         'stability_score': 0.75, 'synthesizability': 0.85},
    ]
    plot_generated_structures(structures_info)
    
    print("所有测试图表已生成在 results/ 目录下")




