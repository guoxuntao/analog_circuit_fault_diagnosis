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

# target_time = np.arange(T_START, T_END, 1/SAMPLING_RATE)
target_time = np.linspace(T_START, T_END, int((T_END - T_START) * SAMPLING_RATE), endpoint=False)
base_output_path = r"D:\work\FaultDiagnosis\data\row"
folder_name = f"SK_SR{int(SAMPLING_RATE/1e3)}k_T{(T_END*1000)}ms_Deg_50_Group_50"
output_dir = os.path.join(base_output_path, folder_name)
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 故障模式定义
# fault_modes = [
#     ("None", 1.0),
#     ("C1", 1.3), ("C1", 0.7),
#     ("R2", 1.3), ("R2", 0.7),
#     ("R3", 1.3), ("R3", 0.7),
#     ("R4", 1.3), ("R4", 0.7),
#     ("R5", 1.3), ("R5", 0.7)
# ]

# fault_modes = [
#     ("None", 1.0),
#     ("C1", 1.4), ("C1", 0.6),
#     ("C2", 1.4), ("C2", 0.6),
#     ("R2", 1.4), ("R2", 0.6),
#     ("R3", 1.4), ("R3", 0.6),
#     ("R4", 1.4), ("R4", 0.6),
#     ("R5", 1.4), ("R5", 0.6)
# ]
fault_modes = [
    ("None", 1.0),
    ("C1", 1.5), ("C1", 0.5),
    ("C2", 1.5), ("C2", 0.5),
    ("R2", 1.5), ("R2", 0.5),
    ("R3", 1.5), ("R3", 0.5),
    ("R4", 1.5), ("R4", 0.5),
    ("R5", 1.5), ("R5", 0.5)
]

# 图片中的标称值
nominal_values = {
    "R1": "1k", "R2": "3k", "R3": "2k",
    "R4": "4k", "R5": "4k",
    "C1": "5n", "C2": "5n"
}

# ==========================================
# 2. 修正后的网表模版
# ==========================================
# 参数格式: PULSE(V1 V2 Tdelay Trise Tfall Ton Tperiod)
# ---------------------------------------------------------------------
# 0   : 初始电压 (V_initial) = 0V
# 5   : 脉冲峰值电压 (V_on) = 5V
# 1u  : 延迟时间 (T_delay) = 1 µs (仿真开始后 1µs 才发波)
# 1u  : 上升时间 (T_rise) = 1 µs (从 0V 变到 5V 耗时)
# 10u : 下降时间 (T_fall) = 10 µs (从 5V 变回 0V 耗时)
# 10u : 脉冲宽度 (T_on)   = 10 µs (在 5V 保持的时间，不含上升下降沿)
# 10m : 脉冲周期 (T_period)= 10 ms (重复频率 100Hz)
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
.step param run 1 50 1
.end
"""

# ==========================================
# 3. 仿真执行逻辑
# ==========================================
runner = SimRunner(output_folder=sim_folder, simulator=LTSPICE_EXE_PATH)

for component, drift in fault_modes:
    fault_label = f"{component}_{'up' if drift > 1 else 'down'}" if component != "None" else "Normal"
    print(f"\n[Info] Processing: {fault_label}")

    # 准备参数
    current_params = {f"p_{k}": v for k, v in nominal_values.items()}
    for k in nominal_values:
        current_params[f"t_{k}"] = "TR" if k.startswith('R') else "TC"
    current_params['t_end'] = str(T_END)

    # 注入故障值
    if component != "None":
        val_str = nominal_values[component]
        num = float(val_str.replace('k', 'e3').replace('n', 'e-9'))
        current_params[f"p_{component}"] = f"{num * drift}"
        current_params[f"t_{component}"] = "0"

    # 生成临时网表
    net_path = os.path.join(sim_folder, f"temp_{fault_label}.net")
    with open(net_path, 'w') as f:
        f.write(netlist_template.format(**current_params))

    # 执行仿真
    job = runner.run(SpiceEditor(net_path))
    runner.wait_completion() 
    
    raw_file = job.raw_file
    if not os.path.exists(raw_file):
        continue

    # 数据读取与重采样
    raw_data = RawRead(raw_file)
    steps = raw_data.get_steps()
    num_runs = len(steps) if steps else 1
    time_trace = raw_data.get_trace('time')
    
    all_runs_dfs = []
    monitored_nodes = ['V(1)', 'V(2)', 'V(3)', 'V(4)'] # 对应图中红色节点 1, 2, 3, 4(Vout)

    for i in range(num_runs):
        t_orig = time_trace.get_wave(i)
        run_data = {'Run_ID': i + 1, 'Label': fault_label, 'Time': target_time}
        
        for node in monitored_nodes:
            v_orig = raw_data.get_trace(node).get_wave(i)
            interp_func = interp1d(t_orig, v_orig, kind='linear', fill_value="extrapolate")
            run_data[node] = interp_func(target_time)

        all_runs_dfs.append(pd.DataFrame(run_data))

    # 保存结果
    if all_runs_dfs:
        df_final = pd.concat(all_runs_dfs, ignore_index=True)
        file_path = os.path.join(output_dir, f"{fault_label}.csv")
        df_final.to_csv(file_path, index=False)
        print(f"      -> Data saved to: {file_path}")

print(f"\n[Done] All fault simulations for SK circuit are finished.") 