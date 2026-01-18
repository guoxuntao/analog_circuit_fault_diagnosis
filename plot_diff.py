import pandas as pd
import matplotlib.pyplot as plt
import os

# 1. 目录配置
data_dir = r"D:\work\FaultDiagnosis\data\row\SK_SR2000k_T0.5ms_Deg_20_Group_1000"
target_node = 'V(4)'

# 2. 获取目录下所有的 csv 文件
files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]

plt.figure(figsize=(14, 7))

# 3. 遍历每个文件并提取 Run_ID 为 1 的波形
for file in files:
    file_path = os.path.join(data_dir, file)
    
    # 为了节省内存，可以分块读取或只读取特定行，这里采用先读取再筛选
    df = pd.read_csv(file_path)
    
    # 提取 Run_ID 为 1 的波形数据
    sample_data = df[df['Run_ID'] == 1]
    
    # 获取该文件的故障标签（假设文件名就是类别名，或者从 Label 列取第一个值）
    fault_label = sample_data['Label'].iloc[0] if not sample_data.empty else file
    
    if not sample_data.empty:
        plt.plot(sample_data['Time'], sample_data[target_node], label=fault_label, linewidth=1.5)
    else:
        print(f"警告: 文件 {file} 中没有找到 Run_ID 为 1 的数据")

# 4. 图表修饰
plt.title(f'Comparison of Different Fault Types (Node {target_node})', fontsize=14)
plt.xlabel('Time (s)', fontsize=12)
plt.ylabel('Voltage (V)', fontsize=12)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize='small') # 图例放在外侧
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()

# 5. 显示或保存
plt.show()