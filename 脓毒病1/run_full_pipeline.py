"""
完整流水线脚本：插补 + 训练
============================

该脚本协调整个实验流程：
1. 对 final_res 文件夹下的数据集进行各种插补
2. 使用插补后的数据训练模型
3. 生成汇总报告

使用方法：
    python run_full_pipeline.py

可选参数：
    --skip-imputation: 跳过插补步骤，直接训练模型
    --skip-training: 只运行插补，不训练模型
"""

import os
import sys
import time
import subprocess
import argparse
from datetime import datetime
from tqdm import tqdm

# ========================================
# 配置
# ========================================

# 插补方法脚本
IMPUTATION_SCRIPTS = [
    {'name': 'Zero', 'script': 'impute/impute_zero.py', 'description': '零值插补'},
    {'name': 'Mean', 'script': 'impute/impute_mean.py', 'description': '均值插补'},

    {'name': 'GC', 'script': 'impute/impute_gc.py', 'description': '高斯Copula插补'},
    {'name': 'KNN', 'script': 'impute_advanced/impute_knn.py', 'description': 'K近邻插补'},
    {'name': 'MICE', 'script': 'impute_advanced/impute_mice.py', 'description': 'MICE插补'},
    {'name': 'SVD', 'script': 'impute_advanced/impute_svd.py', 'description': 'SVD插补'}
]

# 训练脚本
TRAINING_SCRIPT = 'train_with_imputed_data.py'

# 输出目录
LOG_DIR = 'pipeline_logs'


# ========================================
# 辅助函数
# ========================================

def safe_print(text, pbar=None):
    """安全打印函数"""
    if pbar:
        tqdm.write(text)
    else:
        print(text)


def run_script(script_path, script_name, pbar=None):
    """运行单个Python脚本"""
    safe_print(f"\n>>> 正在运行: {script_name}", pbar)
    safe_print(f"    脚本: {script_path}", pbar)

    # 检查脚本是否存在
    if not os.path.exists(script_path):
        safe_print(f"[ERROR] 脚本文件不存在: {script_path}", pbar)
        return False, 0

    # 运行脚本
    start_time = time.time()

    try:
        process = subprocess.Popen(
            [sys.executable, script_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding='utf-8',
            errors='replace',
            bufsize=1
        )

        # 实时读取输出
        for line in process.stdout:
            safe_print(f"    | {line.strip()}", pbar)

        process.wait()
        returncode = process.returncode
        elapsed_time = time.time() - start_time

        if returncode == 0:
            safe_print(f"[SUCCESS] {script_name} 完成! 耗时: {elapsed_time:.2f}秒", pbar)
            return True, elapsed_time
        else:
            safe_print(f"[FAILED] {script_name} 失败! 返回码: {returncode}", pbar)
            return False, elapsed_time

    except Exception as e:
        elapsed_time = time.time() - start_time
        safe_print(f"[ERROR] 运行 {script_name} 时发生异常: {e}", pbar)
        import traceback
        safe_print(traceback.format_exc(), pbar)
        return False, elapsed_time


def run_imputation_phase():
    """运行所有插补方法"""
    print("\n" + "="*80)
    print("阶段 1: 数据插补")
    print("="*80)

    results = []

    with tqdm(total=len(IMPUTATION_SCRIPTS),
              desc="插补进度",
              unit="task",
              ncols=100) as pbar:

        for method_info in IMPUTATION_SCRIPTS:
            success, elapsed_time = run_script(
                method_info['script'],
                f"{method_info['name']} ({method_info['description']})",
                pbar
            )

            results.append({
                'name': method_info['name'],
                'script': method_info['script'],
                'success': success,
                'time': elapsed_time
            })

            pbar.update(1)

    # 统计结果
    successful = sum(1 for r in results if r['success'])
    failed = len(results) - successful

    print("\n插补阶段完成:")
    print(f"  成功: {successful}/{len(results)}")
    print(f"  失败: {failed}/{len(results)}")

    return results, failed == 0


def run_training_phase():
    """运行模型训练"""
    print("\n" + "="*80)
    print("阶段 2: 模型训练")
    print("="*80)

    success, elapsed_time = run_script(
        TRAINING_SCRIPT,
        "模型训练"
    )

    if success:
        print(f"\n[SUCCESS] 训练阶段完成! 耗时: {elapsed_time:.2f}秒")
    else:
        print(f"\n[FAILED] 训练阶段失败!")

    return success


def generate_final_report(imputation_results, training_success, total_time):
    """生成最终报告"""
    report_path = os.path.join(LOG_DIR, 'pipeline_report.txt')
    os.makedirs(LOG_DIR, exist_ok=True)

    report_lines = []
    report_lines.append("="*80)
    report_lines.append("完整流水线执行报告")
    report_lines.append("="*80)
    report_lines.append(f"执行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append(f"总耗时: {total_time:.2f}秒 ({total_time/60:.2f}分钟)")
    report_lines.append("")

    # 插补阶段结果
    report_lines.append("="*80)
    report_lines.append("阶段 1: 数据插补")
    report_lines.append("="*80)

    for i, result in enumerate(imputation_results, 1):
        status = "[SUCCESS]" if result['success'] else "[FAILED]"
        time_str = f"{result['time']:.2f}秒"
        report_lines.append(f"\n{i}. {result['name']} - {status}")
        report_lines.append(f"   脚本: {result['script']}")
        report_lines.append(f"   耗时: {time_str}")

    # 训练阶段结果
    report_lines.append("\n" + "="*80)
    report_lines.append("阶段 2: 模型训练")
    report_lines.append("="*80)
    report_lines.append(f"\n状态: {'[SUCCESS]' if training_success else '[FAILED]'}")

    report_lines.append("\n" + "="*80)
    report_lines.append("输出文件位置")
    report_lines.append("="*80)
    report_lines.append("\n插补数据: imputed_data/")
    report_lines.append("训练模型: Outputs/trained_models/")
    report_lines.append("训练结果: Outputs/training_results/")

    report_lines.append("\n" + "="*80)

    # 保存报告
    report_content = '\n'.join(report_lines)
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_content)

    print("\n" + report_content)
    print(f"\n报告已保存到: {report_path}")

    return report_path


# ========================================
# 主函数
# ========================================

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="运行完整的插补+训练流水线")
    parser.add_argument('--skip-imputation', action='store_true',
                       help="跳过插补步骤，直接训练模型")
    parser.add_argument('--skip-training', action='store_true',
                       help="只运行插补，不训练模型")
    args = parser.parse_args()

    print("\n" + "="*80)
    print("  完整流水线：插补 + 训练")
    print("="*80)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)

    total_start_time = time.time()
    imputation_results = []
    training_success = False

    # 阶段 1: 插补
    if not args.skip_imputation:
        imputation_results, imputation_all_success = run_imputation_phase()

        if not imputation_all_success:
            print("\n[WARNING] 部分插补方法执行失败")

            if not args.skip_training:
                response = input("\n是否继续训练模型? (y/n): ")
                if response.lower() != 'y':
                    print("用户取消，退出程序")
                    return 1
    else:
        print("\n[INFO] 跳过插补阶段")

    # 阶段 2: 训练
    if not args.skip_training:
        training_success = run_training_phase()
    else:
        print("\n[INFO] 跳过训练阶段")

    # 生成最终报告
    total_time = time.time() - total_start_time
    generate_final_report(imputation_results, training_success, total_time)

    # 最终状态
    print("\n" + "="*80)
    print("  流水线执行完成")
    print("="*80)

    if args.skip_imputation and args.skip_training:
        print("[INFO] 所有阶段都被跳过")
        return 0
    elif not args.skip_imputation and not args.skip_training:
        if imputation_results and all(r['success'] for r in imputation_results) and training_success:
            print("[SUCCESS] 所有步骤执行成功!")
            return 0
        else:
            print("[WARNING] 部分步骤执行失败，请检查日志")
            return 1
    else:
        print("[SUCCESS] 执行的阶段已完成")
        return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n\n用户中断执行。")
        sys.exit(130)
