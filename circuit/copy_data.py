import shutil
from pathlib import Path

# ================= 配置区 =================
ROOT_DIR = Path("./processed")
PREFIXES = ["FO", "LF", "SK"]
TARGET_DEG = 40
SOURCE_DEGS = [20, 30, 50]
SPLITS = ["test", "val"]
# ==========================================

def copy_csv_files():
    if not ROOT_DIR.exists():
        print(f"错误: 找不到指定的根目录 {ROOT_DIR}")
        return

    for prefix in PREFIXES:
        # 目标文件夹路径 (Deg40)
        target_folder = ROOT_DIR / f"{prefix}_SR2000k_T0.5ms_Deg_{TARGET_DEG}_Group_300"
        if not target_folder.exists():
            print(f"跳过: 找不到目标文件夹 {target_folder.name}")
            continue
            
        print(f"\n>>> 正在处理目标域: {target_folder.name}")

        for split in SPLITS:
            target_split_dir = target_folder / split
            target_split_dir.mkdir(parents=True, exist_ok=True) # 确保目标 test/val 存在

            for deg in SOURCE_DEGS:
                # 源文件夹路径
                source_folder = ROOT_DIR / f"{prefix}_SR2000k_T0.5ms_Deg_{deg}_Group_300"
                source_split_dir = source_folder / split
                
                if not source_split_dir.exists():
                    continue

                # rglob('*.csv') 会自动找到当前目录及子目录下的所有 csv 文件
                for csv_file in source_split_dir.rglob('*.csv'):
                    # 获取相对路径（保留原有的子文件夹结构，如果没有子文件夹就不影响）
                    rel_path = csv_file.relative_to(source_split_dir)
                    
                    # 确定最终保存的目录
                    dest_dir = target_split_dir / rel_path.parent
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    
                    # 【关键】加上 Deg 前缀，防止同名文件互相覆盖
                    new_filename = f"Deg{deg}_{csv_file.name}"
                    dest_file = dest_dir / new_filename
                    
                    # 复制文件
                    shutil.copy2(csv_file, dest_file)
                    
            print(f"  - {split} 目录下的 CSV 文件已从其他域复制完毕。")

    print("\n✅ 所有 CSV 文件复制合并完成！")

if __name__ == "__main__":
    copy_csv_files()