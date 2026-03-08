import os
import sys
import torch
# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
import optuna
from optuna.integration import PyTorchLightningPruningCallback

# 确保这些路径指向你修改后的 Python 文件
from src.models.AnalogFaultTransformer_incipient import AnalogFaultTransformer
from src.datasets.circuit_multinode_dataset import FaultDataModule

class TransformerConfig:
    def __init__(self, seq_len, num_classes, dec_in, **kwargs):
        self.seq_len = seq_len
        self.num_classes = num_classes
        self.dec_in = dec_in
        self.d_model = kwargs.get('d_model', 128)
        self.embed = 'timeF'
        self.freq = 'h'
        self.dropout = kwargs.get('dropout', 0.1)
        self.factor = kwargs.get('factor', 3)
        self.output_attention = False
        self.use_norm = False
        self.geomattn_dropout = kwargs.get('geomattn_dropout', 0.1)
        self.alpha = kwargs.get('alpha', 0.5)
        self.kernel_size = kwargs.get('kernel_size', 3)
        self.requires_grad = False
        self.wv = kwargs.get('wv', 'db2')
        self.m = kwargs.get('m', 2)
        self.d_ff = kwargs.get('d_ff', 512)
        self.activation = 'gelu'
        self.e_layers = kwargs.get('e_layers', 2)
        self.learning_rate = kwargs.get('learning_rate', 1e-4)


def objective(trial, dm, actual_seq_len, dataset_name, circuit_type, TARGET_NODES):
    params = {
        'd_model': trial.suggest_categorical('d_model', [64, 128, 256]),
        'dropout': trial.suggest_float('dropout', 0.0, 0.3),
        'geomattn_dropout': trial.suggest_float('geomattn_dropout', 0.0, 0.3),
        'alpha': trial.suggest_float('alpha', 0.3, 0.7),
        'kernel_size': trial.suggest_categorical('kernel_size', [3, 5, 7]),
        'd_ff': trial.suggest_categorical('d_ff', [256, 512, 1024]),
        'e_layers': trial.suggest_int('e_layers', 1, 3),
        'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True),
        'factor': trial.suggest_int('factor', 1, 5),
        'm': trial.suggest_int('m', 1, 3),
        'wv': trial.suggest_categorical('wv', ['db2', 'db4', 'haar'])
    }

    configs = TransformerConfig(
        seq_len=actual_seq_len,
        num_classes=dm.num_classes,
        dec_in=dm.input_dim,
        **params
    )
    model = AnalogFaultTransformer(configs)

    logger = TensorBoardLogger(
        save_dir=f"tb_logs_incipient\\tb_logs_{circuit_type}_incipient_optuna",
        name=f"{dataset_name}_trial_{trial.number}"
    )

    checkpoint_callback = ModelCheckpoint(
        monitor='val_MulticlassAccuracy',
        mode='max',
        save_top_k=1,
        filename='best-{epoch:02d}-{val_MulticlassAccuracy:.3f}'
    )

    trainer = pl.Trainer(
        max_epochs=100,
        accelerator="auto",
        devices=1,
        precision=32,
        logger=logger,
        callbacks=[checkpoint_callback, PyTorchLightningPruningCallback(trial, monitor='val_MulticlassAccuracy')],
        log_every_n_steps=5,
        num_sanity_val_steps=0,
        enable_progress_bar=False
    )

    trainer.fit(model, datamodule=dm)
    return trainer.callback_metrics['val_MulticlassAccuracy'].item()


if __name__ == '__main__':
    torch.set_float32_matmul_precision('high')
    BASE_DIR = r"D:\work\FaultDiagnosis\data\processed_incipient"
    datasets = [d for d in os.listdir(BASE_DIR) if os.path.isdir(os.path.join(BASE_DIR, d))]

    for dataset_name in datasets:
        print(f"\n{'='*80}")
        print(f"开始参数搜索: {dataset_name}")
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

        dm = FaultDataModule(
            train_dir=TRAIN_PATH,
            val_dir=VAL_PATH,
            test_dir=TEST_PATH,
            target_nodes=TARGET_NODES,
            batch_size=1024
        )
        dm.setup()

        sample_batch = next(iter(dm.val_dataloader()))
        actual_seq_len = sample_batch[0].shape[1]

        study = optuna.create_study(
            direction='maximize',
            study_name=f"{dataset_name}_optimization",
            storage=f"sqlite:///optuna_{dataset_name}.db",
            load_if_exists=True
        )

        study.optimize(
            lambda trial: objective(trial, dm, actual_seq_len, dataset_name, circuit_type, TARGET_NODES),
            n_trials=30,
            timeout=None
        )

        print(f"\n最优参数: {study.best_params}")
        print(f"最优验证准确率: {study.best_value:.4f}")

        # 使用最优参数训练最终模型
        best_configs = TransformerConfig(
            seq_len=actual_seq_len,
            num_classes=dm.num_classes,
            dec_in=dm.input_dim,
            **study.best_params
        )
        model = AnalogFaultTransformer(best_configs)

        logger = TensorBoardLogger(
            save_dir=f"tb_logs_incipient\\tb_logs_{circuit_type}_incipient",
            name=f"{dataset_name}_best"
        )

        checkpoint_callback = ModelCheckpoint(
            monitor='val_MulticlassAccuracy',
            mode='max',
            save_top_k=1,
            filename='best-fault-{epoch:02d}-{val_MulticlassAccuracy:.3f}',
            save_last=True
        )

        trainer = pl.Trainer(
            max_epochs=400,
            accelerator="auto",
            devices=1,
            precision=32,
            logger=logger,
            callbacks=[LearningRateMonitor(logging_interval='epoch'), checkpoint_callback],
            log_every_n_steps=5,
            num_sanity_val_steps=2
        )

        trainer.fit(model, datamodule=dm)
        trainer.test(model, datamodule=dm, ckpt_path='best')

        print(f"\n数据集 {dataset_name} 完成！\n")