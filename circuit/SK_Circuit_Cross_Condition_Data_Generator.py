import os
import pandas as pd
import numpy as np
from PyLTSpice import SimRunner, RawRead, SpiceEditor
from scipy.interpolate import interp1d

# ==========================================
# 0. 核心功能：高斯白噪声注入函数
# ==========================================
def add_awgn(signal, snr_db):
    """根据指定的信噪比(SNR)向一维信号中注入高斯白噪声"""
    if snr_db is None:
        return signal  # 如果 SNR 为 None，则不加噪声
    
    sig_power = np.mean(signal ** 2)
    if sig_power == 0:
        return signal
        
    snr_linear = 10 ** (snr_db / 10)
    noise_power = sig_power / snr_linear
    noise = np.random.normal(0, np.sqrt(noise_power), size=len(signal))
    return signal + noise

# ==========================================
# 1. 配置路径与参数
# ==========================================
LTSPICE_EXE_PATH = r"C:\Users\guoxuntao\AppData\Local\Programs\ADI\LTspice\LTspice.exe"

sim_folder = './sim_output'
if not os.path.exists(sim_folder):
    os.makedirs(sim_folder)

SAMPLING_RATE = 2e6   # 2 MHz (采样间隔 0.5us)
T_START = 0
T_END = 0.5e-3          # 0.5 ms
target_time = np.linspace(T_START, T_END, int((T_END - T_START) * SAMPLING_RATE), endpoint=False)
base_output_path = r"D:\work\FaultDiagnosis\data\row\add_noise\SK"

# ==========================================
# 1. 配置路径与参数 (仅保留噪声梯度)
# ==========================================

EXPERIMENT_GROUPS = [
    # --- 基础基线 ---
    {"group_name": "Base_Source_NoNoise", "snr": None},

    # --- Task: 纯噪声梯度 (探究信号鲁棒性, 10-70dB) ---
    {"group_name": "Task_SNR70", "snr": 70}, # 极微弱干扰
    {"group_name": "Task_SNR60", "snr": 60},
    {"group_name": "Task_SNR50", "snr": 50},
    {"group_name": "Task_SNR40", "snr": 40},
    {"group_name": "Task_SNR30", "snr": 30}, # 轻度干扰
    {"group_name": "Task_SNR20", "snr": 20}, # 重度干扰
    {"group_name": "Task_SNR10", "snr": 10}, # 极限干扰
]

fault_modes = [
    ("None", 1.0),
    ("C1", 1.5), ("C1", 0.5),
    ("C2", 1.5), ("C2", 0.5),
    ("R2", 1.5), ("R2", 0.5),
    ("R3", 1.5), ("R3", 0.5),
    ("R4", 1.5), ("R4", 0.5),
    ("R5", 1.5), ("R5", 0.5)
]

nominal_values = {
    "R1": "1k", "R2": "3k", "R3": "2k",
    "R4": "4k", "R5": "4k",
    "C1": "5n", "C2": "5n"
}

# ==========================================
# 2. 修正后的网表模版 (已移除温度控制)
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
# 3. 仿真执行逻辑 (外层循环遍历实验组)
# ==========================================
runner = SimRunner(output_folder=sim_folder, simulator=LTSPICE_EXE_PATH)

for exp in EXPERIMENT_GROUPS:
    exp_name = exp["group_name"]
    current_snr = exp["snr"]
    
    print(f"\n{'='*60}")
    print(f"[开始仿真组] {exp_name} | SNR: {current_snr if current_snr else 'None'} dB")
    print(f"{'='*60}")

    # 为当前实验组创建独立文件夹
    folder_name = f"SK_{exp_name}_Deg_50_Group_50"
    output_dir = os.path.join(base_output_path, folder_name)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for component, drift in fault_modes:
        fault_label = f"{component}_{'up' if drift > 1 else 'down'}" if component != "None" else "Normal"
        print(f" -> Processing: {fault_label}")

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
            print(f"    [警告] 找不到 raw 文件: {raw_file}，跳过该项。")
            continue

        # 数据读取与重采样
        raw_data = RawRead(raw_file)
        steps = raw_data.get_steps()
        num_runs = len(steps) if steps else 1
        time_trace = raw_data.get_trace('time')
        
        all_runs_dfs = []
        monitored_nodes = ['V(1)', 'V(2)', 'V(3)', 'V(4)']

        for i in range(num_runs):
            t_orig = time_trace.get_wave(i)
            run_data = {'Run_ID': i + 1, 'Label': fault_label, 'Time': target_time}
            
            for node in monitored_nodes:
                v_orig = raw_data.get_trace(node).get_wave(i)
                # 1. 线性插值
                interp_func = interp1d(t_orig, v_orig, kind='linear', fill_value="extrapolate")
                v_interp = interp_func(target_time)
                
                # 2. 注入噪声
                v_noisy = add_awgn(v_interp, current_snr)
                
                run_data[node] = v_noisy

            all_runs_dfs.append(pd.DataFrame(run_data))

        # 保存结果
        if all_runs_dfs:
            df_final = pd.concat(all_runs_dfs, ignore_index=True)
            file_path = os.path.join(output_dir, f"{fault_label}.csv")
            df_final.to_csv(file_path, index=False)

print(f"\n[任务完成] 实验的跨工况数据集已全部生成！")