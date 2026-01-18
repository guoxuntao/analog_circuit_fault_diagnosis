import os
import pandas as pd
import numpy as np
from PyLTSpice import SimRunner, RawRead, SpiceEditor

# ==========================================
# 1. 配置路径
# ==========================================
LTSPICE_EXE_PATH = r"C:\Users\guoxuntao\AppData\Local\Programs\ADI\LTspice\LTspice.exe"
# 修改：定义保存文件夹，而不是单一文件
output_dir = "D:\\work\\FaultDiagnosis\\data\\FO"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

sim_folder = './sim_output'

# 故障配置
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
# 2. 网表模版 (保持不变)
# ==========================================
netlist_template = """* Fault Diagnosis Biquad Filter
.lib LTC.lib
.param TR=0.05
.param TC=0.10
.param val_R1={p_R1}
.param val_R2={p_R2}
.param val_R3={p_R3}
.param val_C1={p_C1}
.param val_C2={p_C2}

Vp vpos 0 15
Vn vneg 0 -15
Vin input 0 AC 1

R3 input 1 {{mc(val_R3, TR)}}
R1 1 2     {{mc(val_R1, TR)}}
C1 1 2     {{mc(val_C1, TC)}}
R2 6 1     {{mc(val_R2, TR)}}
XU1 0 1 vpos vneg 2 LT1001

R4 2 3     {{mc(1.6k, TR)}}
C2 3 4     {{mc(val_C2, TC)}}
XU2 0 3 vpos vneg 4 LT1001

R5 4 5 {{mc(5.1k, TR)}}
R6 5 6 {{mc(5.1k, TR)}}
XU3 0 5 vpos vneg 6 LT1001
R9 2 7 {{mc(10k, TR)}}
R7 6 7 {{mc(10k, TR)}}
R10 input 7 {{mc(10k, TR)}}
R8 7 8 {{mc(10k, TR)}}
XU4 0 7 vpos vneg 8 LT1001

.ac dec 100 10 1Meg
.step param run 1 300 1
.end
"""

# ==========================================
# 3. 执行仿真与逐个保存
# ==========================================
runner = SimRunner(output_folder=sim_folder, simulator=LTSPICE_EXE_PATH)

for component, drift in fault_modes:
    # 确定标签名
    fault_label = f"{component}_{'up' if drift > 1 else 'down'}" if component != "None" else "Normal"
    print(f"[Info] Simulating and Saving: {fault_label}...")

    # 参数计算
    current_params = {f"p_{k}": v for k, v in nominal_values.items()}
    if component != "None":
        val_str = nominal_values[component]
        num = float(val_str.replace('k', 'e3').replace('n', 'e-9'))
        current_params[f"p_{component}"] = f"{num * drift}"

    # 写入并运行
    net_path = "temp_sim.net"
    with open(net_path, 'w') as f:
        f.write(netlist_template.format(**current_params))

    runner.run(SpiceEditor(net_path))
    raw, log = next(iter(runner))
    raw_data = RawRead(raw)
    
    steps = raw_data.get_steps()
    num_runs = len(steps) if steps else 1
    freq = raw_data.get_trace('frequency').get_wave(0).real

    # 临时收集当前故障模式的数据
    current_mode_data = []
    for node in ['V(2)', 'V(3)', 'V(8)']:
        trace = raw_data.get_trace(node)
        for i in range(num_runs):
            v_complex = trace.get_wave(i)
            v_db = 20 * np.log10(np.abs(v_complex))
            
            for f_idx, f_val in enumerate(freq):
                current_mode_data.append({
                    'Run_ID': i + 1,
                    'Frequency': f_val,
                    'Node': node,
                    'Magnitude_dB': v_db[f_idx]
                })

    # --- 关键修改：将当前模式直接转为 DataFrame 并透视 ---
    df_temp = pd.DataFrame(current_mode_data)
    df_pivot = df_temp.pivot_table(
        index=['Run_ID', 'Frequency'], 
        columns='Node', 
        values='Magnitude_dB'
    ).reset_index()
    
    # 添加标签列（可选，因为文件名已经包含标签）
    df_pivot['Label'] = fault_label
    
    # 保存为独立文件
    file_path = os.path.join(output_dir, f"{fault_label}.csv")
    df_pivot.to_csv(file_path, index=False)
    
    print(f"      -> Saved {len(df_pivot)} rows to {file_path}")

print(f"\n[Success] All datasets are ready in folder: {output_dir}")