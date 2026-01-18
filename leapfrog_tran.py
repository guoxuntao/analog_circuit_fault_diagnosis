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
folder_name = f"LF_SR{int(SAMPLING_RATE/1e3)}k_T{(T_END*1000)}ms_Deg_20_Group_1000"
output_dir = os.path.join(base_output_path, folder_name)
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 定义故障器件及漂移系数 (1.2为+20%, 0.8为-20%)
fault_components = ["R1", "R2", "R4", "R5", "R7", "R9", "R12", "R13", "C1", "C2"]
fault_modes = [("None", 1.0)] # 正常模式
for comp in fault_components:
    fault_modes.append((comp, 1.2))
    fault_modes.append((comp, 0.8))

# 对应图片中的标称值
nominal_values = {
    "R1": "10k", "R2": "10k", "R3": "10k", "R4": "10k", "R5": "10k", 
    "R6": "10k", "R7": "10k", "R8": "10k", "R9": "10k", "R10": "10k", 
    "R11": "10k", "R12": "10k", "R13": "10k",
    "C1": "10n", "C2": "20n", "C3": "20n", "C4": "10n"
}

# ==========================================
# 2. 蛙跳滤波电路网表模版
# ==========================================
netlist_template = """* Leapfrog Filter Fault Diagnosis
.lib LTC.lib
.param TR=0.05
.param TC=0.10

* 标称值注入
{params_block}

* 容差系数控制 (故障器件设为0)
{tols_block}

Vp vpos 0 15
Vn vneg 0 -15
Vin input 0 PULSE(0 5 1u 1u 10u 10u 500u)

* --- 电路拓扑 ---
* Stage 1
R1 input 1 {{mc(val_R1, tol_R1)}}
R2 1 2 {{mc(val_R2, tol_R2)}}
C1 1 2 {{mc(val_C1, tol_C1)}}
R3 1 6 {{mc(val_R3, tol_R3)}}
XU1 0 1 vpos vneg 2 LT1001
* In+)In-)V+)V-)OUT
* Stage 2
R4 2 3 {{mc(val_R4, tol_R4)}}
R5 3 4 {{mc(val_R5, tol_R5)}}
R13 3 8 {{mc(val_R13, tol_R13)}}
XU2 0 3 vpos vneg 4 LT1001

* Stage 3 (积分器)
R6 4 5 {{mc(val_R6, tol_R6)}}
C2 5 6 {{mc(val_C2, tol_C2)}}
XU3 0 5 vpos vneg 6 LT1001

* Stage 4
R7 6 7 {{mc(val_R7, tol_R7)}}
C3 7 8 {{mc(val_C3, tol_C3)}}
R12 7 12 {{mc(val_R12, tol_R12)}}
XU4 0 7 vpos vneg 8 LT1001

* Stage 5
R8 8 9 {{mc(val_R8, tol_R8)}}
R9 9 10 {{mc(val_R9, tol_R9)}}
XU5 0 9 vpos vneg 10 LT1001

* Stage 6
R10 10 11 {{mc(val_R10, tol_R10)}}
R11 11 12 {{mc(val_R11, tol_R11)}}
C4 11 12 {{mc(5n, TC)}}
XU6 0 11 vpos vneg 12 LT1001

.tran {t_end}
.step param run 1 1000 1
.end
"""

# ==========================================
# 3. 执行仿真逻辑
# ==========================================
runner = SimRunner(output_folder=sim_folder, simulator=LTSPICE_EXE_PATH)

for component, drift in fault_modes:
    fault_label = f"{component}_{'up' if drift > 1 else 'down'}" if component != "None" else "Normal"
    print(f"\n[Info] Simulating: {fault_label}...")

    # 生成参数块
    p_lines = [f".param val_{k}={v}" for k, v in nominal_values.items()]
    t_lines = []
    for k in nominal_values:
        if k == component:
            t_lines.append(f".param tol_{k}=0")
        else:
            t_lines.append(f".param tol_{k}=" + ("TR" if k.startswith('R') else "TC"))
    
    # 针对故障值进行覆盖
    if component != "None":
        val_str = nominal_values[component]
        num = float(val_str.replace('k', 'e3').replace('n', 'e-9').replace('u', 'e-6'))
        p_lines = [line if f"val_{component}=" not in line else f".param val_{component}={num * drift}" for line in p_lines]

    net_content = netlist_template.format(
        params_block="\n".join(p_lines),
        tols_block="\n".join(t_lines),
        t_end=T_END
    )

    net_path = os.path.join(sim_folder, f"temp_{fault_label}.net")
    with open(net_path, 'w') as f:
        f.write(net_content)

    job = runner.run(SpiceEditor(net_path))
    runner.wait_completion() 
    raw_file = job.raw_file
    
    if not os.path.exists(raw_file):
        continue

    # 读取并保存 12 个测点
    raw_data = RawRead(raw_file)
    steps = raw_data.get_steps()
    num_runs = len(steps) if steps else 1
    time_trace = raw_data.get_trace('time')
    
    # 定义要提取的所有测点 V(1) 到 V(12)
    nodes_to_save = [f'V({i})' for i in range(1, 13)]
    all_runs_dfs = []

    for i in range(num_runs):
        t_orig = time_trace.get_wave(i)
        run_data = {'Run_ID': i + 1, 'Label': fault_label, 'Time': target_time}
        
        for node in nodes_to_save:
            try:
                v_orig = raw_data.get_trace(node).get_wave(i)
                interp_func = interp1d(t_orig, v_orig, kind='linear', fill_value="extrapolate")
                run_data[node] = interp_func(target_time)
            except:
                run_data[node] = np.zeros_like(target_time) # 防止个别点读取失败

        all_runs_dfs.append(pd.DataFrame(run_data))

    if all_runs_dfs:
        df_final = pd.concat(all_runs_dfs, ignore_index=True)
        file_path = os.path.join(output_dir, f"{fault_label}.csv")
        df_final.to_csv(file_path, index=False)
        print(f"      -> Saved {len(nodes_to_save)} nodes to {file_path}")

print(f"\n[Success] All tasks completed.")