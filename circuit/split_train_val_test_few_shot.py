import pandas as pd
import os
from sklearn.model_selection import train_test_split

def split_csv_for_few_shot(input_dir, output_root, train_nums=[6, 12, 24, 36], val_num=50, test_num=150):
    """
    input_dir: 原始 CSV 文件目录
    output_root: 输出根目录
    train_nums: 训练集样本数列表 (Run_ID 的数量)
    val_num: 验证集样本数 (固定 50)
    test_num: 测试集样本数 (固定 150)
    """
    
    # 1. 获取 CSV 文件
    csv_files = [f for f in os.listdir(input_dir) 
                 if f.endswith('.csv') and os.path.isfile(os.path.join(input_dir, f))]
    
    if not csv_files:
        print(f"错误：在输入目录 {input_dir} 中没有找到 CSV 文件。")
        return

    print(f"找到 {len(csv_files)} 个 CSV 文件，准备处理...")
    print(f"配置: Test={test_num}, Val={val_num}, Train_Sizes={train_nums}")

    for file_name in csv_files:
        file_path = os.path.join(input_dir, file_name)
        df = pd.read_csv(file_path)
        
        # 2. 按 Run_ID 获取唯一值
        unique_runs = df['Run_ID'].unique()
        total_runs = len(unique_runs)
        
        # 检查数据量是否足够支持最大分割需求 (Test + Val + Max_Train)
        min_required = test_num + val_num + max(train_nums)
        if total_runs < min_required:
            print(f"跳过 {file_name}: Run_ID 总数 ({total_runs}) 不足，至少需要 {min_required}。")
            continue

        # ==========================================
        # 核心分割逻辑
        # ==========================================
        
        # 3. 锁定随机种子，确保所有实验的 Test 和 Val 是一样的，保证公平性
        # 第一步：分出测试集 (150)
        temp_ids, test_ids = train_test_split(
            unique_runs, 
            test_size=test_num, 
            random_state=42, # 固定种子
            shuffle=True
        )
        
        # 第二步：从剩余数据中分出验证集 (50)
        train_pool_ids, val_ids = train_test_split(
            temp_ids, 
            test_size=val_num, 
            random_state=42, # 固定种子
            shuffle=True
        )

        # 缓存 Test 和 Val 的 DataFrame，避免重复筛选
        val_df = df[df['Run_ID'].isin(val_ids)]
        test_df = df[df['Run_ID'].isin(test_ids)]

        # 4. 循环生成不同大小的训练集
        for t_size in train_nums:
            # 检查剩余池是否够分 (虽然前面检查过总数，这里双重保险)
            if len(train_pool_ids) < t_size:
                print(f"  [警告] 剩余样本不足以生成 {t_size} 个训练样本，跳过该配置。")
                continue

            # 从训练池中抽取 t_size 个样本
            # 这里 random_state=42 保证如果 t_size=6 的样本大概率包含在 t_size=12 中 (取决于实现，通常建议由小到大包含)
            # 或者每次都随机抽取。这里使用随机抽取。
            current_train_ids, _ = train_test_split(
                train_pool_ids,
                train_size=t_size,
                random_state=42,
                shuffle=True
            )
            
            # 筛选训练数据
            train_df = df[df['Run_ID'].isin(current_train_ids)]

            # 5. 定义针对该 Shot 的输出目录
            # 结构示例: processed/shot_6/train/file.csv
            shot_dir_name = f"shot_{t_size}"
            current_output_dir = os.path.join(output_root, shot_dir_name)
            
            train_dir = os.path.join(current_output_dir, "train")
            val_dir = os.path.join(current_output_dir, "val")
            test_dir = os.path.join(current_output_dir, "test")

            for folder in [train_dir, val_dir, test_dir]:
                os.makedirs(folder, exist_ok=True)

            # 6. 保存文件
            # 注意：虽然 Val 和 Test 在所有 shot 中是一样的，但为了方便读取，通常每个 shot 文件夹下都保存一份
            train_df.to_csv(os.path.join(train_dir, file_name), index=False)
            val_df.to_csv(os.path.join(val_dir, file_name), index=False)
            test_df.to_csv(os.path.join(test_dir, file_name), index=False)

            print(f"文件 {file_name} -> {shot_dir_name} 保存完毕: Train={len(current_train_ids)}, Val={len(val_ids)}, Test={len(test_ids)}")

# ==========================================
# 参数配置
# ==========================================
raw_data_path = r"D:\work\FaultDiagnosis\data\row\LF_SR2000k_T0.5ms_Deg_30_Group_1000" 
processed_data_path = r"D:\work\FaultDiagnosis\data\processed\LF_SR2000k_T0.5ms_Deg_30_Group_1000_few_shot"

# 执行分割
# 训练集: 6, 12, 24, 36
# 验证集: 50
# 测试集: 150
split_csv_for_few_shot(
    raw_data_path, 
    processed_data_path, 
    train_nums=[6, 12, 24, 36, 48], 
    val_num=50, 
    test_num=150
)