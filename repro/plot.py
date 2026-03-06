import pandas as pd
import matplotlib.pyplot as plt

# 1. 读取数据
file_path = r"D:\work\FaultDiagnosis\data\processed\SK_SR2000k_T0.5ms_Deg_30_Group_300_few_shot\shot_6\val\Normal.csv"
df = pd.read_csv(file_path)

# 2. 创建画布
plt.figure(figsize=(12, 6))

# 3. 按 Run_ID 分组并绘图
# 蒙特卡洛仿真中，每个 Run_ID 代表一次独立的电路实验
for run_id, group in df.groupby('Run_ID'):
    plt.plot(group['Time'], group['V(1)'], label=f'Run {run_id}', alpha=0.5)
    break

# 4. 图表修饰
plt.title('Transient Response of V(4) - Monte Carlo Simulation')
plt.xlabel('Time (s)')
plt.ylabel('Voltage V(4) (V)')
plt.grid(True, linestyle='--', alpha=0.7)

# 如果 Run_ID 太多，图例会挡住图表，可以只显示前几个或者不显示图例
# plt.legend(loc='upper right', ncol=2, fontsize='small') 

plt.tight_layout()
plt.show()