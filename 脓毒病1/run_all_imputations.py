"""
运行所有插补方法的统一脚本 (修复进度条显示版)
=============================
自动运行所有6种插补方法，并完美适配tqdm进度条。
"""

import os
import sys
import time
import subprocess
from datetime import datetime
from tqdm import tqdm

# ========================================
# 配置
# ========================================

# 插补方法列表
IMPUTATION_METHODS = [
    {
        'name': 'Zero',
        'script': 'impute/impute_zero.py',
        'description': '零值插补 - 将所有缺失值替换为0'
    },
    {
        'name': 'Mean',
        'script': 'impute/impute_mean.py',
        'description': '均值插补 - 用每列均值填充缺失值'
    },
    {
        'name': 'GC',
        'script': 'impute/impute_gc.py',
        'description': '高斯Copula插补 - 基于Copula理论的EM算法'
    },
    {
        'name': 'KNN',
        'script': 'impute_advanced/impute_knn.py',
        'description': 'K近邻插补 - 使用K个最近邻样本的加权平均'
    },
    {
        'name': 'MICE',
        'script': 'impute_advanced/impute_mice.py',
        'description': 'MICE插补 - 多重插补链式方程，迭代预测缺失值'
    },
    {
        'name': 'SVD',
        'script': 'impute_advanced/impute_svd.py',
        'description': 'SVD插补 - 基于奇异值分解的低秩矩阵近似'
    }
]

# 输出目录
OUTPUT_DIR = 'imputed_data'
LOG_DIR = 'imputation_logs'


# ========================================
# 辅助函数
# ========================================

def safe_print(text, pbar=None):
    """
    安全打印函数。
    如果有进度条，使用tqdm.write打印在进度条上方；
    否则使用普通print。
    """
    if pbar:
        tqdm.write(text)
    else:
        print(text)

def run_imputation(method_info, pbar=None):
    """
    运行单个插补方法
    修复：使用 Popen 和 tqdm.write 处理子进程输出
    """
    name = method_info['name']
    script = method_info['script']
    description = method_info['description']

    # 更新进度条描述
    if pbar:
        pbar.set_description(f"正在执行: {name}")

    safe_print(f"\n>>> [{name}] {description}", pbar)
    safe_print(f"    脚本: {script}", pbar)

    # 检查脚本是否存在
    if not os.path.exists(script):
        safe_print(f"[ERROR] 错误: 脚本文件不存在: {script}", pbar)
        return False, 0

    # 运行脚本
    start_time = time.time()

    try:
        # 使用 Popen 代替 run，以便实时捕获输出并通过 tqdm.write 打印
        # stdout=subprocess.PIPE, stderr=subprocess.STDOUT 将错误也重定向到标准输出
        process = subprocess.Popen(
            [sys.executable, script],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding='utf-8',
            errors='replace',
            bufsize=1  # 行缓冲
        )

        # 实时读取子进程输出
        for line in process.stdout:
            # 去除行尾换行符，因为tqdm.write会自动添加换行
            safe_print(f"    | {line.strip()}", pbar)
        
        # 等待进程结束
        process.wait()
        returncode = process.returncode
        elapsed_time = time.time() - start_time

        # 检查是否成功
        if returncode == 0:
            safe_print(f"[SUCCESS] {name} 完成! 耗时: {elapsed_time:.2f}秒", pbar)
            return True, elapsed_time
        else:
            safe_print(f"[FAILED] {name} 失败! 返回码: {returncode}", pbar)
            return False, elapsed_time

    except Exception as e:
        elapsed_time = time.time() - start_time
        safe_print(f"[ERROR] 运行 {name} 时发生异常: {e}", pbar)
        import traceback
        # 这里简单的把traceback转成字符串打印，避免直接print
        safe_print(traceback.format_exc(), pbar)
        return False, elapsed_time


def generate_summary_report(results, total_time):
    """生成汇总报告 (逻辑不变，仅微调打印)"""
    report_path = os.path.join(LOG_DIR, 'imputation_summary.txt')
    os.makedirs(LOG_DIR, exist_ok=True)

    # 生成报告内容
    report_lines = []
    report_lines.append("="*80)
    report_lines.append("插补方法执行汇总报告")
    report_lines.append("="*80)
    report_lines.append(f"执行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append(f"总耗时: {total_time:.2f}秒 ({total_time/60:.2f}分钟)")
    report_lines.append("")

    successful = sum(1 for r in results if r['success'])
    failed = len(results) - successful

    report_lines.append(f"总方法数: {len(results)}")
    report_lines.append(f"成功: {successful}")
    report_lines.append(f"失败: {failed}")
    report_lines.append("")
    report_lines.append("="*80)
    report_lines.append("详细结果")
    report_lines.append("="*80)

    for i, result in enumerate(results, 1):
        status = "[SUCCESS]" if result['success'] else "[FAILED]"
        time_str = f"{result['time']:.2f}秒" if result['time'] else "N/A"
        report_lines.append(f"\n{i}. {result['name']} - {status}")
        report_lines.append(f"   描述: {result['description']}")
        report_lines.append(f"   耗时: {time_str}")

    report_lines.append("\n" + "="*80)
    report_lines.append("输出文件位置")
    report_lines.append("="*80)

    if os.path.exists(OUTPUT_DIR):
        # 动态获取所有子文件夹
        try:
            subdirs = [d for d in os.listdir(OUTPUT_DIR) if os.path.isdir(os.path.join(OUTPUT_DIR, d))]
            for method_name in sorted(subdirs):
                method_dir = os.path.join(OUTPUT_DIR, method_name)
                files = [f for f in os.listdir(method_dir) if f.endswith('.csv')]
                if files:
                    report_lines.append(f"\n{method_name.upper()}:")
                    report_lines.append(f"  目录: {method_dir}")
                    report_lines.append(f"  文件数: {len(files)}")
        except Exception as e:
            report_lines.append(f"无法扫描输出目录: {e}")

    report_lines.append("\n" + "="*80)

    # 保存报告
    report_content = '\n'.join(report_lines)
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_content)

    # 此时进度条已结束，可以直接使用 print
    print("\n" + report_content)
    print(f"\n报告已保存到: {report_path}")

    return report_path


# ========================================
# 主函数
# ========================================

def main():
    """主函数"""
    # 初始头部信息（在进度条开始前）
    print("\n" + "="*80)
    print("  运行所有插补方法")
    print("="*80)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"插补方法总数: {len(IMPUTATION_METHODS)}")
    print(f"日志目录: {LOG_DIR}/")
    print("-" * 80)

    # 创建目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    results = []
    total_start_time = time.time()

    # ==========================================
    # TQDM 进度条上下文
    # ==========================================
    # ncols: 设置宽度，防止过长换行
    # bar_format: 自定义格式，包含剩余时间估算
    with tqdm(total=len(IMPUTATION_METHODS),
              desc="总体进度",
              unit="task",
              ncols=100,
              bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]") as pbar:

        for i, method_info in enumerate(IMPUTATION_METHODS):
            # 运行插补 (传入 pbar 用于安全打印)
            success, elapsed_time = run_imputation(method_info, pbar)

            results.append({
                'name': method_info['name'],
                'description': method_info['description'],
                'script': method_info['script'],
                'success': success,
                'time': elapsed_time
            })
            
            # 完成一个任务，更新进度条
            pbar.update(1)

    # ==========================================
    # 进度条结束后
    # ==========================================
    
    total_time = time.time() - total_start_time
    print("\n" + "="*80)
    print("  执行完成 - 生成报告")
    print("="*80)

    # 生成汇总报告
    report_path = generate_summary_report(results, total_time)

    # 最终状态
    successful = sum(1 for r in results if r['success'])
    failed = len(results) - successful
    
    if failed == 0:
        print("\n[SUCCESS] 所有插补方法执行成功!")
        return 0
    else:
        print(f"\n[WARNING] 有 {failed} 个方法执行失败，请检查日志")
        return 1

if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n\n用户中断执行。")
        sys.exit(130)