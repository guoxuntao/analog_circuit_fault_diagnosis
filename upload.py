from huggingface_hub import HfApi

api = HfApi()

api.upload_large_folder(
    folder_path="D:\work\FaultDiagnosis\huggingface\processed_incipient", repo_id="xuntao/Analog_Circuit_Fault_Diagnosis",
    repo_type="dataset"
)