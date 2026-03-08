import os
import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
import sys
# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

# 确保这些路径指向你修改后的 Python 文件
from src.models.AnalogFaultTransformer_few_shot import AnalogFaultTransformer,AnalogFaultPretrainModule
from src.datasets.circuit_multinode_dataset import FaultDataModule

class UnfreezeBackboneCallback(pl.Callback):
    def __init__(self, unfreeze_at_epoch=5):
        super().__init__()
        self.unfreeze_at_epoch = unfreeze_at_epoch

    def on_fit_start(self, trainer, pl_module):
        """训练开始时，冻结除了分类器以外的所有部分"""
        print(f"\n❄️ [Stage 1] Freezing Backbone. Only Classifier will be trained until epoch {self.unfreeze_at_epoch}.\n")
        
        # 1. 先冻结 backbone 里的所有参数（包括 embedding 和 encoder）
        for param in pl_module.backbone.parameters():
            param.requires_grad = False
        
        # 2. 唯独解冻 backbone 内部的 classifier
        # 路径：pl_module -> backbone (TransformerDiagnosisModel) -> classifier
        for param in pl_module.backbone.classifier.parameters():
            param.requires_grad = True

    def on_train_epoch_start(self, trainer, pl_module):
        """到达指定 Epoch 时解冻"""
        if trainer.current_epoch == self.unfreeze_at_epoch:
            print(f"\n🔥 [Stage 2] Unfreeze at Epoch {trainer.current_epoch}! Starting Full Fine-tuning.\n")
            
            # 解冻整个 backbone（包含 encoder 和 classifier）
            for param in pl_module.backbone.parameters():
                param.requires_grad = True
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
    # 配置所有电路和shot数
    CIRCUIT_NAMES = [
        'SK_SR2000k_T0.5ms_Deg_30_Group_300_few_shot',
        'FO_SR2000k_T0.5ms_Deg_30_Group_300_few_shot',
        'LF_SR2000k_T0.5ms_Deg_30_Group_300_few_shot'
    ]
    SHOT_NUMS = ['shot_6', 'shot_12', 'shot_24', 'shot_36', 'shot_48']

    # 循环训练所有电路和shot配置
    for CIRCUIT_NAME in CIRCUIT_NAMES:
        circuit_type = CIRCUIT_NAME.split('_')[0]

        # 根据电路类型确定输入节点
        if circuit_type == 'SK':
            TARGET_NODES = ['V(1)', 'V(2)', 'V(3)', 'V(4)']
        elif circuit_type == 'FO':
            TARGET_NODES = ['V(1)', 'V(2)', 'V(3)', 'V(4)', 'V(5)', 'V(6)', 'V(7)', 'V(8)']
        elif circuit_type == 'LF':
            TARGET_NODES = ['V(1)', 'V(2)', 'V(3)', 'V(4)', 'V(5)', 'V(6)', 'V(7)', 'V(8)', 'V(9)', 'V(10)', 'V(11)', 'V(12)']

        for SHOT_NUM in SHOT_NUMS:
            print(f"\n{'='*80}")
            print(f"开始训练: {circuit_type} - {SHOT_NUM}")
            print(f"{'='*80}\n")

            # 1. 路径配置
            BASE_DATA_PATH = f"D:\\work\\FaultDiagnosis\\data\\processed_few_shot\\{CIRCUIT_NAME}\\{SHOT_NUM}"
            TRAIN_PATH = os.path.join(BASE_DATA_PATH, "train")
            VAL_PATH = os.path.join(BASE_DATA_PATH, "val")
            TEST_PATH = os.path.join(BASE_DATA_PATH, "test")

            # 预训练权重路径
            import glob
            pretrain_dir = f"D:\\work\\FaultDiagnosis\\tb_logs_no_fault\\tb_logs_{circuit_type}_no_fault\\{circuit_type}_SR2000k_T0.5ms_Deg_30_Group_1000_no_fault\\version_0\\checkpoints\\"
            ckpt_files = glob.glob(os.path.join(pretrain_dir, "*.ckpt"))

            if ckpt_files:
                PRETRAIN_CKPT_PATH = ckpt_files[0]
                print(f"找到预训练权重: {PRETRAIN_CKPT_PATH}")
            else:
                PRETRAIN_CKPT_PATH = None
                print(f"警告: 未找到预训练权重，将使用随机初始化训练")

            # 2. 日志记录器
            logger = TensorBoardLogger(
                save_dir=f"tb_logs_fewshot\\{circuit_type}",
                name=f"{circuit_type}_{SHOT_NUM}"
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
            model = AnalogFaultTransformer(configs)
            # ==========================================
            # 修正后的加载逻辑：直接操作 state_dict
            # ==========================================
            if os.path.exists(PRETRAIN_CKPT_PATH):
                print(f"正在加载预训练权重: {PRETRAIN_CKPT_PATH} ...")
                
                # 1. 直接读取文件，不实例化 PretrainModule
                # map_location='cpu' 防止显存挤占
                checkpoint = torch.load(PRETRAIN_CKPT_PATH, map_location='cpu')
                
                # 2. 获取参数字典
                # 预训练模型的 key 格式通常是 "backbone.encoder.xxx", "backbone.classifier.xxx"
                state_dict = checkpoint['state_dict']
                
                # 3. 关键步骤：过滤掉不匹配的层
                # 我们要剔除 'classifier' (因为类别数从 1 变到了 11，形状对不上)
                # 我们也要剔除 'decoder' (因为预训练是 MLPDecoder 输出 SeqLen，微调模型可能不需要它或结构不同)
                filtered_state_dict = {k: v for k, v in state_dict.items() 
                                    if 'classifier' not in k and 'decoder' not in k}
                
                # 4. 加载到当前的微调模型中
                # model 也是 LightningModule，它的结构里也有 'backbone'，所以 key 是可以对上的
                missing_keys, unexpected_keys = model.load_state_dict(filtered_state_dict, strict=False)
                
                print("权重加载完成！(已跳过 classifier 和 decoder)")
                print(f"  - 成功加载的层数: {len(filtered_state_dict)}")
                print(f"  - 微调模型中未初始化的层 (主要是 classifier): {len(missing_keys)}")
                
            else:
                print("!!! 警告 !!! 未加载预训练权重，正在从头训练 (Scratch Training)")
            lr_monitor = LearningRateMonitor(logging_interval='epoch')
            
            # 修改 monitor 为报错信息中提示的 'train_MulticlassAccuracy'
            checkpoint_callback = ModelCheckpoint(
                monitor='train_MulticlassAccuracy',  # 必须与日志输出的 key 完全对应
                mode='max',
                save_top_k=1,
                filename='best-fault-{epoch:02d}-{train_MulticlassAccuracy:.3f}',
                save_last=True
            )
            stage_callback = UnfreezeBackboneCallback(unfreeze_at_epoch=5)
            # 6. 定义训练器
            trainer = pl.Trainer(
                max_epochs=1000,
                accelerator="auto", 
                devices=1,
                precision=32,
                logger=logger,
                callbacks=[lr_monitor, checkpoint_callback, stage_callback],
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
            print(f"\n--- 训练结束，正在加载最佳模型进行测试 ---")
            # 'best' 会自动寻找 checkpoint_callback.best_model_path
            trainer.test(model, datamodule=dm, ckpt_path='best')