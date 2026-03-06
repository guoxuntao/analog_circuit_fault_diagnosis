import os
import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import ModelCheckpoint

# 确保导入你修改后的模型和现有的 DataModule
from src.datasets.circuit_multinode_dataset_diffusion import FaultDataModule
from src.models.TimeVAE import TimeVAELightning

def run_adapter_finetuning():
    # --- 1. 路径与全局配置 ---
    # 数据根目录
    BASE_DATA_PATH = r"D:\work\FaultDiagnosis\data\processed\SK_SR2000k_T0.5ms_Deg_30_Group_300_few_shot\shot_6"
    TRAIN_PATH = os.path.join(BASE_DATA_PATH, "train")
    VAL_PATH = os.path.join(BASE_DATA_PATH, "val")
    TEST_PATH = os.path.join(BASE_DATA_PATH, "test")
    
    # 基础模型路径（无故障预训练模型）
    PRETRAINED_CKPT = r"D:\work\FaultDiagnosis\tb_logs_v1\TimeVAE_TimeDecomposition_Reconstruction\version_3\checkpoints\best-timevae-1000pt-epoch=548-val_loss=7.0286.ckpt"
    
    # 训练参数
    TARGET_NODES = ['V(1)', 'V(2)', 'V(3)', 'V(4)']
    MAX_EPOCHS = 100           # 小样本微调通常 30-50 epoch 足够
    LEARNING_RATE = 1e-5      # 适配器微调通常使用较小的学习率
    BATCH_SIZE = 32           # 小样本建议较小的 batch size

    # --- 2. 确定需要微调的故障列表 ---
    # 自动获取 train 目录下所有的 CSV 文件，排除 Normal.csv
    all_csv_files = [f for f in os.listdir(TRAIN_PATH) if f.endswith('.csv') and 'Normal' not in f]
    
    # 获取故障类型名称，例如从 "C1_down.csv" 提取 "C1_down"
    fault_types = [f.replace('.csv', '') for f in all_csv_files]
    
    print(f"检测到以下 {len(fault_types)} 种故障类型需要专项微调:")
    print(fault_types)
    GLOBAL_MIN = [-0.1151, -1.1221, -0.9867, -1.9907]
    GLOBAL_MAX = [3.5465, 2.0115, 1.5999, 3.1772]
    # --- 3. 循环训练每一个故障专家 ---
    for f_type in fault_types:
        print(f"\n" + "="*50)
        print(f"开始微调专家适配器: {f_type}")
        print("="*50)

        # 3.1 实例化 DataModule (假设你的 DM 支持通过特定方式只加载某个文件)
        # 注意：如果你的 FaultDataModule 还不支持指定文件，请参考前文修改其逻辑
        dm = FaultDataModule(
            train_dir=TRAIN_PATH,
            val_dir=VAL_PATH,
            test_dir=TEST_PATH,
            target_nodes=TARGET_NODES,
            batch_size=BATCH_SIZE,
            fault_type=f_type,
            global_min=GLOBAL_MIN,
            global_max=GLOBAL_MAX
        )
        dm.setup()

        # 3.2 加载预训练的基础模型并激活适配器
        model = TimeVAELightning.load_from_checkpoint(
            PRETRAINED_CKPT,
            use_adapter=True,      # 激活适配器逻辑
            learning_rate=LEARNING_RATE,
            strict=False           # 允许忽略缺失的 adapter 权重并自动初始化
        )

        # 3.3 配置日志记录器 (为每种故障建立独立的 TensorBoard 路径)
        logger = TensorBoardLogger(
            save_dir="tb_logs_adapters",
            name=f"Expert_{f_type}"
        )

        # 3.4 配置 Checkpoint 回调
        checkpoint_cb = ModelCheckpoint(
            dirpath=f"checkpoints/adapters/{f_type}",
            filename=f"adapter-{f_type}-best",
            monitor='val_loss',
            mode='min'
        )

        # 3.5 实例化 Trainer 并开始微调
        trainer = pl.Trainer(
            max_epochs=MAX_EPOCHS,
            accelerator="auto",
            devices=1,
            logger=logger,
            callbacks=[checkpoint_cb],
            enable_progress_bar=True,
            # 针对小样本，可以关闭一些不必要的检查以加快启动
            num_sanity_val_steps=0 
        )

        trainer.fit(model, datamodule=dm)
        
        # 3.6 保存最终的适配器权重（可选，Checkpoint 已包含）
        final_path = f"final_adapters/adapter_expert_{f_type}.ckpt"
        os.makedirs("final_adapters", exist_ok=True)
        trainer.save_checkpoint(final_path)
        
        print(f"完成微调: {f_type}，模型已保存至 {final_path}")

if __name__ == '__main__':
    run_adapter_finetuning()