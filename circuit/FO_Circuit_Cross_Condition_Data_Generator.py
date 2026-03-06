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
T_END = 0.5e-3          # 0.5 ms (足够观察脉冲及其瞬态响应)

target_time = np.linspace(T_START, T_END, int((T_END - T_START) * SAMPLING_RATE), endpoint=False)
base_output_path = r"D:\work\FaultDiagnosis\data\row\add_noise\FO"

# --- 新增：定义噪声梯度实验组 ---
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
    ("R1", 1.5), ("R1", 0.5),
    ("R2", 1.5), ("R2", 0.5),
    ("R3", 1.5), ("R3", 0.5),
    ("C1", 1.5), ("C1", 0.5),
    ("C2", 1.5), ("C2", 0.5)
]

nominal_values = {
    "R1": "6.2k", "R2": "6.2k", "R3": "6.2k",
    "C1": "5n", "C2": "5n"
}

# ==========================================
# 2. 修改后的网表模版
# ==========================================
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
.step param run 1 300 1
.end
"""

# ==========================================
# 3. 执行仿真逻辑 (双层循环：外层SNR，内层故障模式)
# ==========================================
runner = SimRunner(output_folder=sim_folder, simulator=LTSPICE_EXE_PATH)

for exp in EXPERIMENT_GROUPS:
    exp_name = exp["group_name"]
    current_snr = exp["snr"]
    
    print(f"\n{'='*60}")
    print(f"[开始仿真组] {exp_name} | SNR: {current_snr if current_snr else 'None'} dB")
    print(f"{'='*60}")

    # 动态生成包含实验组名称的输出文件夹，防止相互覆盖
    folder_name = f"FO_{exp_name}_SR{int(SAMPLING_RATE/1e3)}k_T{(T_END*1000)}ms_Deg_40_Group_300"
    output_dir = os.path.join(base_output_path, folder_name)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for component, drift in fault_modes:
        # 1. 确定故障标签
        fault_label = f"{component}_{'up' if drift > 1 else 'down'}" if component != "None" else "Normal"
        print(f"\n[Info] Simulating: {fault_label}...")

        # 2. 参数初始化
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
        job = runner.run(SpiceEditor(net_path))
        runner.wait_completion() 
        
        # 6. 获取生成的 RAW 数据路径
        raw_file = job.raw_file
        
        if not os.path.exists(raw_file):
            print(f"      [Error] Raw file not found: {raw_file}")
            continue

        # 7. 读取并向量化插值 + 注入噪声
        raw_data = RawRead(raw_file)
        steps = raw_data.get_steps()
        num_runs = len(steps) if steps else 1
        time_trace = raw_data.get_trace('time')
        
        all_runs_dfs = []

        print(f"      -> Resampling and adding noise to {num_runs} runs...")
        for i in range(num_runs):
            t_orig = time_trace.get_wave(i)
            
            run_data = {
                'Run_ID': i + 1,
                'Label': fault_label,
                'Time': target_time
            }
            
            for node in ['V(1)', 'V(2)', 'V(3)', 'V(4)', 'V(5)', 'V(6)', 'V(7)', 'V(8)']:
                v_orig = raw_data.get_trace(node).get_wave(i)
                
                # 步骤 A：向量化插值
                interp_func = interp1d(t_orig, v_orig, kind='linear', fill_value="extrapolate")
                v_interp = interp_func(target_time)
                
                # 步骤 B：注入指定 SNR 的高斯白噪声
                v_noisy = add_awgn(v_interp, current_snr)
                
                run_data[node] = v_noisy

            all_runs_dfs.append(pd.DataFrame(run_data))

        # 8. 保存 CSV
        if all_runs_dfs:
            df_final = pd.concat(all_runs_dfs, ignore_index=True)
            file_path = os.path.join(output_dir, f"{fault_label}.csv")
            df_final.to_csv(file_path, index=False)
            print(f"      -> Saved to {file_path}")

print(f"\n[Success] All tasks completed across all SNR groups.")