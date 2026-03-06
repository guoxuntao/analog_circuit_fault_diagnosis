import os
import pandas as pd
import numpy as np
from PyLTSpice import SimRunner, RawRead, SpiceEditor
from scipy.interpolate import interp1d

# ==========================================
# 1. 配置路径与参数
# ==========================================
LTSPICE_EXE_PATH = r"C:\Users\guoxuntao\AppData\Local\Programs\ADI\LTspice\LTspice.exe"

sim_folder = './sim_output'
if not os.path.exists(sim_folder):
    os.makedirs(sim_folder)

SAMPLING_RATE = 2e6   # 2 MHz
T_START = 0
T_END = 0.5e-3        # 0.5 ms
target_time = np.linspace(T_START, T_END, int((T_END - T_START) * SAMPLING_RATE), endpoint=False)

base_output_path = r"D:\work\FaultDiagnosis\data\row"
# 文件夹名称体现出 5% 步长特征
folder_name = f"SK_SR{int(SAMPLING_RATE/1e3)}k_T{(T_END*1000)}ms_Mix_Group50"
output_dir = os.path.join(base_output_path, folder_name)
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 标称值定义
nominal_values = {
    "R1": "1k", "R2": "3k", "R3": "2k",
    "R4": "4k", "R5": "4k",
    "C1": "5n", "C2": "5n"
}

# 故障仿真范围定义
# 比如：0.5 (50%) 到 1.5 (150%)，步长 0.05 (5%)
DRIFT_RANGE = np.arange(0.5, 1.55, 0.05) 
COMPONENTS_TO_FAULT = ["C1", "C2", "R2", "R3", "R4", "R5"]

# ==========================================
# 2. 网表模版 (保持不变)
# ==========================================
netlist_template = """* Sallen-Key Circuit Refined
.lib LTC.lib
.param TR=0.05
.param TC=0.10
.param val_R1={p_R1}
.param val_R2={p_R2}
.param val_R3={p_R3}
.param val_R4={p_R4}
.param val_R5={p_R5}
.param val_C1={p_C1}
.param val_C2={p_C2}
.param t_R1={t_R1}
.param t_R2={t_R2}
.param t_R3={t_R3}
.param t_R4={t_R4}
.param t_R5={t_R5}
.param t_C1={t_C1}
.param t_C2={t_C2}
Vp vpos 0 15
Vn vneg 0 -15
Vin input 0 PULSE(0 5 1u 1u 10u 10u 500u)
R1 input 1 {{mc(val_R1, t_R1)}}
R2 1 4     {{mc(val_R2, t_R2)}}
C2 1 0     {{mc(val_C2, t_C2)}}
C1 1 2     {{mc(val_C1, t_C1)}}
R3 2 0     {{mc(val_R3, t_R3)}}
XU1 2 3 vpos vneg 4 LT1001
R4 3 0     {{mc(val_R4, t_R4)}}
R5 3 4     {{mc(val_R5, t_R5)}}
.tran {t_end}
.step param run 1 50 1
.end
"""

# ==========================================
# 3. 仿真执行逻辑
# ==========================================
runner = SimRunner(output_folder=sim_folder, simulator=LTSPICE_EXE_PATH)

# --- 1. 首先跑一次 Normal 状态 ---
print(f"\n[Info] Processing: Normal (Baseline)")
current_params = {f"p_{k}": v for k, v in nominal_values.items()}
for k in nominal_values:
    current_params[f"t_{k}"] = "TR" if k.startswith('R') else "TC"
current_params['t_end'] = str(T_END)

net_path = os.path.join(sim_folder, "temp_Normal.net")
with open(net_path, 'w') as f:
    f.write(netlist_template.format(**current_params))

job = runner.run(SpiceEditor(net_path))
runner.wait_completion()

# 处理 Normal 数据并保存
raw_data = RawRead(job.raw_file)
time_trace = raw_data.get_trace('time')
monitored_nodes = ['V(1)', 'V(2)', 'V(3)', 'V(4)']
normal_dfs = []
for i in range(len(raw_data.get_steps())):
    t_orig = time_trace.get_wave(i)
    run_data = {'Run_ID': i + 1, 'Label': 'Normal', 'Drift': 1.0, 'Time': target_time}
    for node in monitored_nodes:
        v_orig = raw_data.get_trace(node).get_wave(i)
        run_data[node] = interp1d(t_orig, v_orig, kind='linear', fill_value="extrapolate")(target_time)
    normal_dfs.append(pd.DataFrame(run_data))
pd.concat(normal_dfs).to_csv(os.path.join(output_dir, "Normal.csv"), index=False)


# --- 2. 遍历每个器件的连续故障程度 ---
for component in COMPONENTS_TO_FAULT:
    print(f"\n[Info] Simulating Fault Category: {component}")
    category_all_data = [] # 用于存储该器件下所有不同故障程度的数据

    for drift in DRIFT_RANGE:
        # 排除接近 1.0 的情况（因为那是 Normal，已经跑过了）
        if 0.98 < drift < 1.02:
            continue
            
        drift_pct = int(round(drift * 100))
        print(f"  -> Severity: {drift_pct}%")

        # 准备参数
        current_params = {f"p_{k}": v for k, v in nominal_values.items()}
        for k in nominal_values:
            current_params[f"t_{k}"] = "TR" if k.startswith('R') else "TC"
        current_params['t_end'] = str(T_END)

        # 注入故障
        val_str = nominal_values[component]
        num = float(val_str.replace('k', 'e3').replace('n', 'e-9'))
        current_params[f"p_{component}"] = f"{num * drift}"
        current_params[f"t_{component}"] = "0" # 故障器件不再考虑随机容差

        # 仿真
        net_path = os.path.join(sim_folder, f"temp_{component}_{drift_pct}.net")
        with open(net_path, 'w') as f:
            f.write(netlist_template.format(**current_params))
        
        job = runner.run(SpiceEditor(net_path))
        runner.wait_completion()

        # 数据读取
        raw_data = RawRead(job.raw_file)
        steps = raw_data.get_steps()
        time_trace = raw_data.get_trace('time')

        for i in range(len(steps)):
            t_orig = time_trace.get_wave(i)
            run_data = {
                'Run_ID': i + 1, 
                'Label': f"{component}", 
                'Drift': round(drift, 2), 
                'Time': target_time
            }
            for node in monitored_nodes:
                v_orig = raw_data.get_trace(node).get_wave(i)
                run_data[node] = interp1d(t_orig, v_orig, kind='linear', fill_value="extrapolate")(target_time)
            category_all_data.append(pd.DataFrame(run_data))

    # 将该器件的所有程度合并保存为一个 CSV
    if category_all_data:
        df_category = pd.concat(category_all_data, ignore_index=True)
        file_path = os.path.join(output_dir, f"{component}_All_Steps.csv")
        df_category.to_csv(file_path, index=False)
        print(f"[Done] Saved all {component} severities to {file_path}")

print(f"\n[Finished] All simulations complete.")