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

SAMPLING_RATE = 2e6   # 2 MHz (采样间隔 0.5us)
T_START = 0
T_END = 0.5e-3          # 0.5 ms (足够观察脉冲及其瞬态响应)

target_time = np.linspace(T_START, T_END, int((T_END - T_START) * SAMPLING_RATE), endpoint=False)
base_output_path = r"D:\work\FaultDiagnosis\data\row"

# ==========================================
# 故障模式定义 (20%-50%, 步长10%)
# ==========================================
fault_modes = [("None", 1.0)]
for comp in ["C1", "C2", "R2", "R3", "R4", "R5"]:
    for drift in [1.2, 1.3, 1.4, 1.5]: # 上偏 20%, 30%, 40%, 50%
        fault_modes.append((comp, drift))
    for drift in [0.8, 0.7, 0.6, 0.5]: # 下偏 20%, 30%, 40%, 50%
        fault_modes.append((comp, drift))

# 图片中的标称值
nominal_values = {
    "R1": "1k", "R2": "3k", "R3": "2k",
    "R4": "4k", "R5": "4k",
    "C1": "5n", "C2": "5n"
}

# ==========================================
# 2. 修正后的网表模版
# ==========================================
netlist_template = """* Sallen-Key Circuit Refined Node Map
.lib LTC.lib
.param TR=0.05
.param TC=0.10

* 基础参数
.param val_R1={p_R1}
.param val_R2={p_R2}
.param val_R3={p_R3}
.param val_R4={p_R4}
.param val_R5={p_R5}
.param val_C1={p_C1}
.param val_C2={p_C2}

* 容差参数 (故障器件时强制为0)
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

* 电路连接
R1 input 1 {{mc(val_R1, t_R1)}}
R2 1 4     {{mc(val_R2, t_R2)}}
C2 1 0     {{mc(val_C2, t_C2)}}
C1 1 2     {{mc(val_C1, t_C1)}}
R3 2 0     {{mc(val_R3, t_R3)}}

* 运放部分: In+(2), In-(3), V+(vpos), V-(vneg), Out(4)
XU1 2 3 vpos vneg 4 LT1001

* 负反馈网络
R4 3 0     {{mc(val_R4, t_R4)}}
R5 3 4     {{mc(val_R5, t_R5)}}

.tran {t_end}
.step param run 1 300 1
.end
"""

# ==========================================
# 3. 仿真执行逻辑
# ==========================================
runner = SimRunner(output_folder=sim_folder, simulator=LTSPICE_EXE_PATH)

for component, drift in fault_modes:
    # 1. 计算当前故障程度并生成 Label
    if component == "None":
        deg_pct = 0
        fault_label = "Normal"
    else:
        deg_pct = int(round(abs(drift - 1.0) * 100))
        fault_label = f"{component}_{'up' if drift > 1 else 'down'}"
        
    print(f"\n[Info] Processing: {fault_label} (Drift: {drift}, Degree: {deg_pct}%)")

    # 2. 根据故障程度动态创建对应文件夹 (例如: ..._Deg_20_Group_50)
    folder_name = f"SK_SR{int(SAMPLING_RATE/1e3)}k_T{(T_END*1000)}ms_Deg_{deg_pct}_Group_300"
    current_output_dir = os.path.join(base_output_path, folder_name)
    if not os.path.exists(current_output_dir):
        os.makedirs(current_output_dir)

    # 3. 准备参数
    current_params = {f"p_{k}": v for k, v in nominal_values.items()}
    for k in nominal_values:
        current_params[f"t_{k}"] = "TR" if k.startswith('R') else "TC"
    current_params['t_end'] = str(T_END)

    # 4. 注入故障值
    if component != "None":
        val_str = nominal_values[component]
        num = float(val_str.replace('k', 'e3').replace('n', 'e-9'))
        current_params[f"p_{component}"] = f"{num * round(drift, 1)}"
        current_params[f"t_{component}"] = "0"

    # 5. 生成临时网表
    net_path = os.path.join(sim_folder, f"temp_{fault_label}.net")
    with open(net_path, 'w') as f:
        f.write(netlist_template.format(**current_params))

    # 6. 执行仿真
    job = runner.run(SpiceEditor(net_path))
    runner.wait_completion() 
    
    raw_file = job.raw_file
    if not os.path.exists(raw_file):
        continue

    # 7. 数据读取与重采样
    raw_data = RawRead(raw_file)
    steps = raw_data.get_steps()
    num_runs = len(steps) if steps else 1
    time_trace = raw_data.get_trace('time')
    
    all_runs_dfs = []
    monitored_nodes = ['V(1)', 'V(2)', 'V(3)', 'V(4)']

    for i in range(num_runs):
        t_orig = time_trace.get_wave(i)
        # DataFrame 内部 Label 保持纯净
        run_data = {'Run_ID': i + 1, 'Label': fault_label, 'Time': target_time}
        
        for node in monitored_nodes:
            v_orig = raw_data.get_trace(node).get_wave(i)
            interp_func = interp1d(t_orig, v_orig, kind='linear', fill_value="extrapolate")
            run_data[node] = interp_func(target_time)

        all_runs_dfs.append(pd.DataFrame(run_data))

    # 8. 保存结果到对应的文件夹下，文件名保持最基础的 fault_label
    if all_runs_dfs:
        df_final = pd.concat(all_runs_dfs, ignore_index=True)
        file_path = os.path.join(current_output_dir, f"{fault_label}.csv")
        df_final.to_csv(file_path, index=False)
        print(f"      -> Data saved to: {file_path}")

print(f"\n[Done] All fault simulations for SK circuit are finished.")