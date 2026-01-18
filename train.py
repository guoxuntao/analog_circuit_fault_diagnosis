from src.datasets.circuit_dataset import AnalogFaultDataset, FaultDataModule
from src.models.resnet_spectrum import AnalogFaultResNet
from src.models.cnn_1d import AnalogFault1DCNN
from src.models.se_fcn import SE_FCN
from src.models.cl import ContrastiveFaultDiagnosis
from src.models.vqvae_gpt import VQVAE_GPT_Diagnosis
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import LearningRateMonitor
from src.models.rqvae_gpt import RQVAE_GPT_Diagnosis
import pytorch_lightning as pl

if __name__ == '__main__':
    # 1. 路径配置
    TRAIN_PATH = r"D:\work\FaultDiagnosis\data\processed\FO_SR2000k_T0.5ms_Deg_20_Group_1000\train"
    TEST_PATH = r"D:\work\FaultDiagnosis\data\processed\FO_SR2000k_T0.5ms_Deg_20_Group_1000\test"
    logger = TensorBoardLogger(
        save_dir="tb_logs", 
        name="AnalogFault_SE_FCN_Experiment_FO",
        version="v4_baseline_SR2000k_T0.5ms_Deg_20_lr_1e-4_epoch_200"  # 如果不设置 version，它依然会自动生成 version_0, 1...
    )
    # 2. 初始化数据模块 
    dm = FaultDataModule(train_dir=TRAIN_PATH, test_dir=TEST_PATH, target_node='V(8)', batch_size=32)
    dm.setup() # 提前执行以获取类别总数

    # 3. 初始化模型
    # model = AnalogFaultResNet(num_classes=dm.num_classes, learning_rate=1e-4)
    # model = AnalogFault1DCNN(num_classes=dm.num_classes, learning_rate=1e-4)
    model = SE_FCN(num_classes=dm.num_classes, learning_rate=1e-4)
    # model = ContrastiveFaultDiagnosis(num_classes=dm.num_classes, input_length=2000, learning_rate=1e-5)
    # model = VQVAE_GPT_Diagnosis(num_classes=dm.num_classes, input_channels=1, learning_rate=1e-4)
    # model = RQVAE_GPT_Diagnosis(num_classes=dm.num_classes, input_channels=1, learning_rate=1e-5)
    lr_monitor = LearningRateMonitor(logging_interval='epoch')
    # 4. 定义训练器
    trainer = pl.Trainer(
        max_epochs=200,
        accelerator="auto", # 自动检测 GPU
        devices=1,
        precision=32,  # 如果 STFT 报错，请保持 32 位精度
        logger=logger,
        callbacks=[lr_monitor]
    )

    # 5. 开始训练
    trainer.fit(model, datamodule=dm)