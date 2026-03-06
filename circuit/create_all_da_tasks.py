import shutil
from pathlib import Path

# ================= 配置区 =================
# 原始数据目录（作为只读数据源）
ROOT_DIR = Path("./data/processed")

# 新生成的 DA 数据集保存目录（防止污染原数据）
OUTPUT_DIR = Path("./data/processed_DA")

# 你要处理的电路前缀，按需修改，例如只写 ["SK"]
PREFIXES = ["FO", "LF", "SK"]

# 所有的故障程度 (Deg)，根据你的截图，我把 0 也加进去了。如果不需要 0，可以删掉。
ALL_DEGS = [20, 30, 40, 50]

# 需要合并的子集
SPLITS = ["test", "val"]
# ==========================================

def create_all_da_datasets():
    if not ROOT_DIR.exists():
        print(f"错误: 找不到指定的根目录 {ROOT_DIR}")
        return

    # 创建输出主目录
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for prefix in PREFIXES:
        print(f"\n" + "="*40)
        print(f"🚀 开始处理电路系列: {prefix}")
        print("="*40)

        for target_deg in ALL_DEGS:
            # 1. 构建目标文件夹名称
            folder_name = f"{prefix}_SR2000k_T0.5ms_Deg_{target_deg}_Group_300"
            src_target_folder = ROOT_DIR / folder_name
            out_target_folder = OUTPUT_DIR / folder_name
            
            if not src_target_folder.exists():
                print(f"⚠️ 找不到源文件夹 {src_target_folder.name}，跳过该 Target 任务。")
                continue

            print(f"\n>>> 正在构建以 Deg_{target_deg} 为基准的 DA 任务集...")

            # 2. 首先，把作为 Target 的完整原始文件夹（包含原有的 train/val/test）复制到新目录
            if out_target_folder.exists():
                print(f"  - 发现旧的输出文件夹，正在清理: {out_target_folder.name}")
                shutil.rmtree(out_target_folder)
            
            shutil.copytree(src_target_folder, out_target_folder)
            print(f"  - 已复制基础数据集 (包含自身 {target_deg} 的 train/val/test)")

            # 3. 找出所有其他的源域 Deg (排除 target_deg 自身)
            source_degs = [d for d in ALL_DEGS if d != target_deg]

            # 4. 把其他源域的 test 和 val 复制过来
            for split in SPLITS:
                out_split_dir = out_target_folder / split
                
                for source_deg in source_degs:
                    src_other_folder = ROOT_DIR / f"{prefix}_SR2000k_T0.5ms_Deg_{source_deg}_Group_300"
                    src_other_split = src_other_folder / split
                    
                    if not src_other_split.exists():
                        continue

                    # 遍历并复制其他域的 csv 文件
                    for csv_file in src_other_split.rglob('*.csv'):
                        # 保持相对路径结构
                        rel_path = csv_file.relative_to(src_other_split)
                        dest_dir = out_split_dir / rel_path.parent
                        dest_dir.mkdir(parents=True, exist_ok=True)
                        
                        # 加上源域的 Deg 前缀
                        new_filename = f"Deg{source_deg}_{csv_file.name}"
                        dest_file = dest_dir / new_filename
                        
                        shutil.copy2(csv_file, dest_file)
                        
                print(f"  - 成功将其他域 ({source_degs}) 的 {split} 集追加合并完毕。")

    print(f"\n✅ 所有跨工况 DA 数据集已成功生成！文件保存在: {OUTPUT_DIR.resolve()}")

if __name__ == "__main__":
    create_all_da_datasets()