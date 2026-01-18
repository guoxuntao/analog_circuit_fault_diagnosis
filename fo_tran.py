import os
import pandas as pd
import numpy as np
from PyLTSpice import SimRunner, RawRead, SpiceEditor
from scipy.interpolate import interp1d

# ==========================================
# 1. 配置路径与参数
# ==========================================
LTSPICE_EXE_PATH = r"C:\\Users\\guoxuntao\\AppData\\Local\\Programs\\ADI\\LTspice\\LTspice.exe"


sim_folder = './sim_output'

SAMPLING_RATE = 2e6   # 2 MHz (采样间隔 0.5us)
T_START = 0
T_END = 0.5e-3          # 0.5 ms (足够观察脉冲及其瞬态响应)

# target_time = np.arange(T_START, T_END, 1/SAMPLING_RATE)
target_time = np.linspace(T_START, T_END, int((T_END - T_START) * SAMPLING_RATE), endpoint=False)
base_output_path = r"D:\work\FaultDiagnosis\data\row"
folder_name = f"FO_SR{int(SAMPLING_RATE/1e3)}k_T{(T_END*1000)}ms_Deg_20_Group_1000"
output_dir = os.path.join(base_output_path, folder_name)
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
# fault_modes = [
#     ("None", 1.0),
#     ("R1", 1.3), ("R1", 0.7),
#     ("R2", 1.3), ("R2", 0.7),
#     ("R3", 1.3), ("R3", 0.7),
#     ("C1", 1.3), ("C1", 0.7),
#     ("C2", 1.3), ("C2", 0.7)
# ]
fault_modes = [
    ("None", 1.0),
    ("R1", 1.2), ("R1", 0.8),
    ("R2", 1.2), ("R2", 0.8),
    ("R3", 1.2), ("R3", 0.8),
    ("C1", 1.2), ("C1", 0.8),
    ("C2", 1.2), ("C2", 0.8)
]
nominal_values = {
    "R1": "6.2k", "R2": "6.2k", "R3": "6.2k",
    "C1": "5n", "C2": "5n"
}

# ==========================================
# 2. 修改后的网表模版 (关键修改点)
# ==========================================
# 使用 {t_R1} 等占位符来动态控制是否启用 mc
netlist_template = """* Fault Diagnosis Biquad Filter
.lib LTC.lib
.param TR=0.05
.param TC=0.10

* 基础数值
.param val_R1={p_R1}
.param val_R2={p_R2}
.param val_R3={p_R3}
.param val_C1={p_C1}
.param val_C2={p_C2}

* 动态容差系数：如果是故障器件，对应的 t_xx 会被设为 0
.param tol_R1={t_R1}
.param tol_R2={t_R2}
.param tol_R3={t_R3}
.param tol_C1={t_C1}
.param tol_C2={t_C2}

Vp vpos 0 15
Vn vneg 0 -15
Vin input 0 PULSE(0 5 1u 1u 10u 10u 500u)

* 使用 mc(值, 动态系数)
R3 input 1 {{mc(val_R3, tol_R3)}}
R1 1 2     {{mc(val_R1, tol_R1)}}
C1 1 2     {{mc(val_C1, tol_C1)}}
R2 1 6     {{mc(val_R2, tol_R2)}}
* In+)In-)V+)V-)OUT
XU1 0 1 vpos vneg 2 LT1001

R4 2 3     {{mc(1.6k, TR)}}
C2 3 4     {{mc(val_C2, tol_C2)}}
XU2 0 3 vpos vneg 4 LT1001

R5 4 5 {{mc(5.1k, TR)}}
R6 5 6 {{mc(5.1k, TR)}}
XU3 0 5 vpos vneg 6 LT1001
R9 2 7 {{mc(10k, TR)}}
R7 6 7 {{mc(10k, TR)}}
R10 input 7 {{mc(10k, TR)}}
R8 7 8 {{mc(10k, TR)}}
XU4 0 7 vpos vneg 8 LT1001

.tran {t_end}
.step param run 1 1000 1
.end
"""

# ==========================================
# 3. 执行仿真逻辑
# ==========================================
runner = SimRunner(output_folder=sim_folder, simulator=LTSPICE_EXE_PATH)

for component, drift in fault_modes:
    # 1. 确定故障标签
    fault_label = f"{component}_{'up' if drift > 1 else 'down'}" if component != "None" else "Normal"
    print(f"\n[Info] Simulating: {fault_label}...")

    # 2. 参数初始化 (保持原样)
    current_params = {f"p_{k}": v for k, v in nominal_values.items()}
    for k in nominal_values:
        current_params[f"t_{k}"] = "TR" if k.startswith('R') else "TC"
    current_params['t_end'] = str(T_END)

    # 3. 故障值处理
    if component != "None":
        val_str = nominal_values[component]
        num = float(val_str.replace('k', 'e3').replace('n', 'e-9').replace('u', 'e-6'))
        current_params[f"p_{component}"] = f"{num * drift}"
        current_params[f"t_{component}"] = "0"

    # 4. 写入网表
    net_path = os.path.join(sim_folder, f"temp_{fault_label}.net")
    with open(net_path, 'w') as f:
        f.write(netlist_template.format(**current_params))

    # 5. 运行仿真任务
    # 将任务提交给 runner
    job = runner.run(SpiceEditor(net_path))
    
    # --- 修正点：正确的等待方式 ---
    # 使用 runner 的方法等待所有当前提交的任务完成
    runner.wait_completion() 
    
    # 6. 获取生成的 RAW 数据路径
    # 在 PyLTSpice 中，job 对象在完成后会记录生成的 raw 路径
    raw_file = job.raw_file
    
    if not os.path.exists(raw_file):
        print(f"      [Error] Raw file not found: {raw_file}")
        continue

    # 7. 读取并向量化插值 (优化性能)
    raw_data = RawRead(raw_file)
    steps = raw_data.get_steps()
    num_runs = len(steps) if steps else 1
    time_trace = raw_data.get_trace('time')
    
    all_runs_dfs = []

    print(f"      -> Resampling {num_runs} runs...")
    for i in range(num_runs):
        t_orig = time_trace.get_wave(i)
        
        run_data = {
            'Run_ID': i + 1,
            'Label': fault_label,
            'Time': target_time
        }
        
        for node in ['V(1)', 'V(2)', 'V(3)', 'V(4)', 'V(5)', 'V(6)', 'V(7)', 'V(8)']:
            v_orig = raw_data.get_trace(node).get_wave(i)
            # 向量化插值：直接作用于 target_time 数组
            interp_func = interp1d(t_orig, v_orig, kind='linear', fill_value="extrapolate")
            run_data[node] = interp_func(target_time)

        all_runs_dfs.append(pd.DataFrame(run_data))

    # 8. 保存 CSV
    if all_runs_dfs:
        df_final = pd.concat(all_runs_dfs, ignore_index=True)
        file_path = os.path.join(output_dir, f"{fault_label}.csv")
        df_final.to_csv(file_path, index=False)
        print(f"      -> Saved to {file_path}")

print(f"\n[Success] All tasks completed.")