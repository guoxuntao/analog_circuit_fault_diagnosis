import os
import sys
import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

# 确保这些路径指向你修改后的 Python 文件
from src.models.AnalogFaultTransformer_incipient_ablation import AnalogFaultTransformer
from src.datasets.circuit_multinode_dataset import FaultDataModule

class TransformerConfig:
    def __init__(self, seq_len, num_classes, dec_in):
        self.seq_len = seq_len
        self.num_classes = num_classes
        self.dec_in = dec_in
        self.embed = 'timeF'
        self.freq = 'h'
        self.output_attention = False
        self.requires_grad = True
        self.use_wavelet = False

def get_circuit_config(circuit_type, seq_len, num_classes, dec_in):
    config = TransformerConfig(seq_len, num_classes, dec_in)

    if circuit_type == 'FO':
        config.d_model = 128
        config.d_ff = 1024
        config.dropout = 0.022656094491644213
        config.factor = 3
        config.geomattn_dropout = 0.12066916225019195
        config.alpha = 0.6581658823046256
        config.kernel_size = 7
        config.wv = 'haar'
        config.m = 2
        config.activation = 'gelu'
        config.e_layers = 3
        config.use_norm = False
        config.learning_rate = 0.00043918771268681615
    elif circuit_type == 'LF':
        config.d_model = 256
        config.d_ff = 1024
        config.dropout = 0.051385926792589076
        config.factor = 4
        config.geomattn_dropout = 0.20079385225087576
        config.alpha = 0.4145108344837982
        config.kernel_size = 5
        config.wv = 'db4'
        config.m = 3
        config.activation = 'gelu'
        config.e_layers = 2
        config.use_norm = False
        config.learning_rate = 0.00016102529776762677
    elif circuit_type == 'SK':
        config.d_model = 128
        config.d_ff = 512
        config.dropout = 0.0025628456571973436
        config.factor = 3
        config.geomattn_dropout = 0.16550406936535725
        config.alpha = 0.3629422965317265
        config.kernel_size = 7
        config.wv = 'haar'
        config.m = 2
        config.activation = 'gelu'
        config.e_layers = 3
        config.use_norm = False
        config.learning_rate = 0.0003626545408609963

    return config


if __name__ == '__main__':
    torch.set_float32_matmul_precision('high')
    BASE_DIR = "D:\work\FaultDiagnosis\data\processed_incipient"
    datasets = [d for d in os.listdir(BASE_DIR) if os.path.isdir(os.path.join(BASE_DIR, d))]

    # 消融实验配置
    ablation_configs = [
        {'name': 'no_wavelet', 'use_wavelet': False, 'alpha': None},
        {'name': 'no_alpha', 'use_wavelet': True, 'alpha': 0.0},
        {'name': 'no_wavelet_no_alpha', 'use_wavelet': False, 'alpha': 0.0}
    ]

    for dataset_name in datasets:
        for ablation in ablation_configs:
            print(f"\n{'='*80}")
            print(f"消融实验: {ablation['name']} - 数据集: {dataset_name}")
            print(f"{'='*80}\n")

            BASE_DATA_PATH = os.path.join(BASE_DIR, dataset_name)
            TRAIN_PATH = os.path.join(BASE_DATA_PATH, "train")
            VAL_PATH = os.path.join(BASE_DATA_PATH, "val")
            TEST_PATH = os.path.join(BASE_DATA_PATH, "test")

            circuit_type = dataset_name.split('_')[0]
            if circuit_type == 'SK':
                TARGET_NODES = ['V(1)', 'V(2)', 'V(3)', 'V(4)']
            elif circuit_type == 'FO':
                TARGET_NODES = ['V(1)', 'V(2)', 'V(3)', 'V(4)', 'V(5)', 'V(6)', 'V(7)', 'V(8)']
            elif circuit_type == 'LF':
                TARGET_NODES = ['V(1)', 'V(2)', 'V(3)', 'V(4)', 'V(5)', 'V(6)', 'V(7)', 'V(8)', 'V(9)', 'V(10)', 'V(11)', 'V(12)']


            logger = TensorBoardLogger(
                save_dir=f"tb_logs_incipient_ablation/tb_logs_{circuit_type}_{ablation['name']}",
                name=dataset_name
            )

            dm = FaultDataModule(
                train_dir=TRAIN_PATH,
                val_dir=VAL_PATH,
                test_dir=TEST_PATH,
                target_nodes=TARGET_NODES,
                batch_size=128
            )
            dm.setup()

            sample_batch = next(iter(dm.val_dataloader()))
            actual_seq_len = sample_batch[0].shape[1]

            configs = get_circuit_config(
                circuit_type=circuit_type,
                seq_len=actual_seq_len,
                num_classes=dm.num_classes,
                dec_in=dm.input_dim
            )

            # 应用消融配置
            if ablation['use_wavelet'] is not None:
                configs.use_wavelet = ablation['use_wavelet']
            if ablation['alpha'] is not None:
                configs.alpha = ablation['alpha']

            model = AnalogFaultTransformer(configs)

            lr_monitor = LearningRateMonitor(logging_interval='epoch')
            checkpoint_callback = ModelCheckpoint(
                monitor='val_MulticlassAccuracy',
                mode='max',
                save_top_k=1,
                filename='best-fault-{epoch:02d}-{val_MulticlassAccuracy:.3f}',
                save_last=True
            )

            trainer = pl.Trainer(
                max_epochs=1000,
                accelerator="auto",
                devices=1,
                precision=32,
                logger=logger,
                callbacks=[lr_monitor, checkpoint_callback],
                log_every_n_steps=5,
                num_sanity_val_steps=2
            )

            print(f"--- 训练配置 ---")
            print(f"消融实验: {ablation['name']}")
            print(f"数据集: {dataset_name}")
            print(f"use_wavelet: {configs.use_wavelet}, alpha: {configs.alpha}")
            print(f"序列长度: {actual_seq_len}, 类别数: {dm.num_classes}")

            trainer.fit(model, datamodule=dm)

            print(f"\n--- 训练结束，正在加载最佳模型进行测试 ---")
            trainer.test(model, datamodule=dm, ckpt_path='best')

            print(f"\n消融实验 {ablation['name']} - 数据集 {dataset_name} 完成！\n")