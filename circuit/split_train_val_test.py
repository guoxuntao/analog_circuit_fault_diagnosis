import pandas as pd
import os
from sklearn.model_selection import train_test_split

def split_csv_to_processed_dir(input_dir, output_root, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    # 检查比例之和是否为 1
    if not (0.99 <= (train_ratio + val_ratio + test_ratio) <= 1.01):
        print("警告：分割比例之和不等于 1，请检查参数。")

    # 1. 定义输出目录
    train_dir = os.path.join(output_root, "train")
    val_dir = os.path.join(output_root, "val")
    test_dir = os.path.join(output_root, "test")
    
    # 2. 创建目录
    for folder in [train_dir, val_dir, test_dir]:
        os.makedirs(folder, exist_ok=True)
        print(f"已确保输出目录存在: {folder}")

    # 3. 获取 CSV 文件
    csv_files = [f for f in os.listdir(input_dir) 
                 if f.endswith('.csv') and os.path.isfile(os.path.join(input_dir, f))]
    
    if not csv_files:
        print(f"错误：在输入目录 {input_dir} 中没有找到 CSV 文件。")
        return

    for file_name in csv_files:
        file_path = os.path.join(input_dir, file_name)
        df = pd.read_csv(file_path)
        
        # 4. 按 Run_ID 获取唯一值
        unique_runs = df['Run_ID'].unique()
        
        if len(unique_runs) < 3:
            print(f"跳过 {file_name}：Run_ID 数量不足，无法分割成三个集合。")
            continue

        # 5. 执行两次分割
        # 第一次分割：分出测试集
        temp_ids, test_ids = train_test_split(
            unique_runs, 
            test_size=test_ratio, 
            random_state=42,
            shuffle=True
        )
        
        # 第二次分割：从剩余数据中分出训练集和验证集
        # 计算验证集在剩余数据中的比例
        adjusted_val_ratio = val_ratio / (train_ratio + val_ratio)
        train_ids, val_ids = train_test_split(
            temp_ids, 
            test_size=adjusted_val_ratio, 
            random_state=42,
            shuffle=True
        )

        # 6. 根据 ID 筛选行数据
        train_df = df[df['Run_ID'].isin(train_ids)]
        val_df = df[df['Run_ID'].isin(val_ids)]
        test_df = df[df['Run_ID'].isin(test_ids)]

        # 7. 保存文件
        train_df.to_csv(os.path.join(train_dir, file_name), index=False)
        val_df.to_csv(os.path.join(val_dir, file_name), index=False)
        test_df.to_csv(os.path.join(test_dir, file_name), index=False)
        
        print(f"完成分割: {file_name}")
        print(f"  -> Train: {len(train_ids)} Runs")
        print(f"  -> Val  : {len(val_ids)} Runs")
        print(f"  -> Test : {len(test_ids)} Runs")

# ==========================================
# 参数配置
# ==========================================
for deg in [20,30,40,50]:
    raw_data_path = f"D:\\work\\FaultDiagnosis\\data\\row\\FO_SR2000k_T0.5ms_Deg_{deg}_Group_300" 
    processed_data_path = f"D:\\work\\FaultDiagnosis\\data\\processed\\FO_SR2000k_T0.5ms_Deg_{deg}_Group_300" 


    # 调用函数，设置比例为 70% 训练, 15% 验证, 15% 测试
    split_csv_to_processed_dir(raw_data_path, processed_data_path, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)