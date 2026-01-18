import pandas as pd
import os
from sklearn.model_selection import train_test_split

def split_csv_to_processed_dir(input_dir, output_root, train_ratio=0.7):
    # 1. 定义输出的训练集和测试集目录
    train_dir = os.path.join(output_root, "train")
    test_dir = os.path.join(output_root, "test")
    
    # 2. 创建目录（如果不存在）
    for folder in [train_dir, test_dir]:
        if not os.path.exists(folder):
            os.makedirs(folder, exist_ok=True)
            print(f"已创建输出目录: {folder}")

    # 3. 获取输入目录下的所有原始 csv 文件
    csv_files = [f for f in os.listdir(input_dir) 
                 if f.endswith('.csv') and os.path.isfile(os.path.join(input_dir, f))]
    
    if not csv_files:
        print(f"错误：在输入目录 {input_dir} 中没有找到 CSV 文件。")
        return

    for file_name in csv_files:
        file_path = os.path.join(input_dir, file_name)
        df = pd.read_csv(file_path)
        
        # 4. 按 Run_ID 获取唯一值并进行 7:3 分割
        # 确保同一条仿真波形的所有时间点都分在同一组
        unique_runs = df['Run_ID'].unique()
        
        if len(unique_runs) < 2:
            print(f"跳过 {file_name}：Run_ID 数量不足，无法分割。")
            continue

        train_ids, test_ids = train_test_split(
            unique_runs, 
            test_size=(1 - train_ratio), 
            random_state=42,
            shuffle=True
        )

        # 5. 根据 ID 筛选行数据
        train_df = df[df['Run_ID'].isin(train_ids)]
        test_df = df[df['Run_ID'].isin(test_ids)]

        # 6. 保存到新目录，保持原文件名不变
        train_df.to_csv(os.path.join(train_dir, file_name), index=False)
        test_df.to_csv(os.path.join(test_dir, file_name), index=False)
        
        print(f"完成分割: {file_name}")
        print(f"  -> 写入 {train_dir} (Runs: {len(train_ids)})")
        print(f"  -> 写入 {test_dir} (Runs: {len(test_ids)})")

# ==========================================
# 参数配置
# ==========================================
# 原始仿真数据存放路径
raw_data_path = r"D:\work\FaultDiagnosis\data\row\SK_SR2000k_T0.5ms_Deg_30" 
# 分割后数据集存放路径
processed_data_path = r"D:\work\FaultDiagnosis\data\processed\SK_SR2000k_T0.5ms_Deg_30"

split_csv_to_processed_dir(raw_data_path, processed_data_path)