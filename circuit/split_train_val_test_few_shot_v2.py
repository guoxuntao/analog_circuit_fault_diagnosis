import pandas as pd
import os
from sklearn.model_selection import train_test_split

def split_csv_for_few_shot(input_dir, output_root, train_nums=[6, 12, 24, 36]):
    """
    input_dir: 原始 CSV 文件目录
    output_root: 输出根目录
    train_nums: 训练集样本数列表 (Run_ID 的数量)
    测试集: 数据集中去除训练集后的所有剩余数据
    """
    
    # 1. 获取 CSV 文件
    csv_files = [f for f in os.listdir(input_dir) 
                 if f.endswith('.csv') and os.path.isfile(os.path.join(input_dir, f))]
    
    if not csv_files:
        print(f"错误：在输入目录 {input_dir} 中没有找到 CSV 文件。")
        return

    print(f"找到 {len(csv_files)} 个 CSV 文件，准备处理...")
    print(f"配置: Train_Sizes={train_nums}, 测试集为剩余所有数据")

    for file_name in csv_files:
        file_path = os.path.join(input_dir, file_name)
        df = pd.read_csv(file_path)
        
        # 2. 按 Run_ID 获取唯一值
        unique_runs = df['Run_ID'].unique()
        total_runs = len(unique_runs)
        
        # 检查数据量是否足够支持最大分割需求
        min_required = max(train_nums) + 1  # 至少需要训练集+1个测试样本
        if total_runs < min_required:
            print(f"跳过 {file_name}: Run_ID 总数 ({total_runs}) 不足，至少需要 {min_required}。")
            continue

        # ==========================================
        # 核心分割逻辑
        # ==========================================

        # 固定随机种子，确保所有实验的划分一致
        # 4. 循环生成不同大小的训练集
        for t_size in train_nums:
            # 检查数据量是否足够
            if total_runs < t_size:
                print(f"  [警告] 样本不足以生成 {t_size} 个训练样本，跳过该配置。")
                continue

            # 从所有数据中抽取 t_size 个样本作为训练集
            train_ids, test_ids = train_test_split(
                unique_runs,
                train_size=t_size,
                random_state=42,
                shuffle=True
            )

            # 筛选训练和测试数据
            train_df = df[df['Run_ID'].isin(train_ids)]
            test_df = df[df['Run_ID'].isin(test_ids)]

            # 5. 定义针对该 Shot 的输出目录
            shot_dir_name = f"shot_{t_size}"
            current_output_dir = os.path.join(output_root, shot_dir_name)

            train_dir = os.path.join(current_output_dir, "train")
            test_dir = os.path.join(current_output_dir, "test")

            for folder in [train_dir, test_dir]:
                os.makedirs(folder, exist_ok=True)

            # 6. 保存文件
            train_df.to_csv(os.path.join(train_dir, file_name), index=False)
            test_df.to_csv(os.path.join(test_dir, file_name), index=False)

            print(f"文件 {file_name} -> {shot_dir_name} 保存完毕: Train={len(train_ids)}, Test={len(test_ids)}")

# ==========================================
# 参数配置
# ==========================================
raw_data_path = r"D:\work\FaultDiagnosis\data\row\FO_SR2000k_T0.5ms_Deg_30_Group_300" 
processed_data_path = r"D:\work\FaultDiagnosis\data\processed_few_shot\FO_SR2000k_T0.5ms_Deg_30_Group_300_few_shot"

# 执行分割
# 训练集: 6, 12, 24, 36, 48
# 测试集: 剩余所有数据
split_csv_for_few_shot(
    raw_data_path,
    processed_data_path,
    train_nums=[6, 12, 24, 36, 48]
)