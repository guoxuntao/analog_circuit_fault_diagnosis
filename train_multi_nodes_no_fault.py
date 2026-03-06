import os
import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint

# 确保这些路径指向你修改后的 Python 文件
from src.models.AnalogFaultTransformer import AnalogFaultPretrainModule 
from src.datasets.circuit_multinode_dataset import FaultDataModule

class TransformerConfig:
    def __init__(self, seq_len, num_classes, dec_in):
        self.seq_len = seq_len
        self.num_classes = num_classes
        self.dec_in = dec_in           # 对应输入变量数 (Channels)
        self.d_model = 128             
        self.embed = 'timeF'
        self.freq = 'h'
        self.dropout = 0.1
        self.factor = 3
        self.output_attention = False
        self.use_norm = False           
        self.geomattn_dropout = 0.1
        self.alpha = 0.5               
        self.kernel_size = 3
        self.requires_grad = False     
        self.wv = 'db2'                
        self.m = 2                     
        self.d_ff = 512                
        self.activation = 'gelu'
        self.e_layers = 2              
        self.learning_rate = 1e-4

if __name__ == '__main__':
    # 1. 路径配置
    BASE_DATA_PATH = r"D:\work\FaultDiagnosis\data\processed\FO_SR2000k_T0.5ms_Deg_30_Group_1000_no_fault"
    TRAIN_PATH = os.path.join(BASE_DATA_PATH, "train")
    VAL_PATH = os.path.join(BASE_DATA_PATH, "val")
    TEST_PATH = os.path.join(BASE_DATA_PATH, "test")
    
    TARGET_NODES = ['V(1)', 'V(2)', 'V(3)', 'V(4)', 'V(5)', 'V(6)', 'V(7)', 'V(8)'] 

    # 2. 日志记录器
    logger = TensorBoardLogger(
        save_dir="tb_logs_FO", 
        name="AnalogFault_Pretrain",
        version="FO_no_fault_WaveletInverseDecoder-epoch=800"
    )

    # 3. 初始化数据模块
    dm = FaultDataModule(
        train_dir=TRAIN_PATH, 
        val_dir=VAL_PATH,
        test_dir=TEST_PATH,
        target_nodes=TARGET_NODES,
        batch_size=128
    )
    dm.setup() 

    sample_batch = next(iter(dm.train_dataloader()))
    actual_seq_len = sample_batch[0].shape[1] 
    
    # 4. 初始化模型
    configs = TransformerConfig(
        seq_len=actual_seq_len, 
        num_classes=dm.num_classes, 
        dec_in=dm.input_dim
    )
    model = AnalogFaultPretrainModule(configs)

    # 5. 回调函数 (核心修改点：monitor)
    lr_monitor = LearningRateMonitor(logging_interval='epoch')
    
    # 修改 monitor 为报错信息中提示的 'val_MulticlassAccuracy'
    checkpoint_callback = ModelCheckpoint(
        monitor='val_loss',      # <--- 监控验证集 Loss
        mode='min',              # <--- Loss 越小越好
        save_top_k=1,            # 只保存最好的那个
        filename='pretrain-{epoch:02d}-{val_loss:.4f}'
    )

    # 6. 定义训练器
    trainer = pl.Trainer(
        max_epochs=800,
        accelerator="auto", 
        devices=1,
        precision=32,
        logger=logger,
        callbacks=[lr_monitor, checkpoint_callback],
        log_every_n_steps=5,
        # 建议开启：确保在训练前先跑一次验证，防止命名错误导致运行几小时后才报错
        num_sanity_val_steps=2 
    )

    # 7. 开始训练
    print(f"--- 训练配置 ---")
    print(f"输入节点: {TARGET_NODES}")
    print(f"序列长度: {actual_seq_len}, 类别数: {dm.num_classes}")
    
    trainer.fit(model, datamodule=dm)

    # 8. 测试阶段
    # print(f"\n--- 训练结束，正在加载最佳模型进行测试 ---")
    # 'best' 会自动寻找 checkpoint_callback.best_model_path
    # trainer.test(model, datamodule=dm, ckpt_path='best')