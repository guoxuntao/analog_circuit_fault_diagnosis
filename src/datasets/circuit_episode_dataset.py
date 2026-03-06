import random
import torch
from torch.utils.data import Dataset

class FewShotEpisodeDataset(Dataset):
    def __init__(
        self,
        base_dataset,
        n_way=5,
        k_shot=1,
        q_query=5,
        episodes_per_epoch=200
    ):
        """
        base_dataset: 你已有的 FaultDataset（__getitem__ -> (x, y)）
        """
        self.base_dataset = base_dataset
        self.n_way = n_way
        self.k_shot = k_shot
        self.q_query = q_query
        self.episodes_per_epoch = episodes_per_epoch

        # 按类别索引
        self.class_to_indices = {}
        for idx in range(len(base_dataset)):
            _, label = base_dataset[idx]
            label = int(label)
            self.class_to_indices.setdefault(label, []).append(idx)

        self.classes = list(self.class_to_indices.keys())

    def __len__(self):
        return self.episodes_per_epoch

    def __getitem__(self, idx):
        selected_classes = random.sample(self.classes, self.n_way)

        support_x, support_y = [], []
        query_x, query_y = [], []

        for new_label, cls in enumerate(selected_classes):
            indices = self.class_to_indices[cls]
            sampled = random.sample(indices, self.k_shot + self.q_query)

            support_ids = sampled[:self.k_shot]
            query_ids = sampled[self.k_shot:]

            for sid in support_ids:
                x, _ = self.base_dataset[sid]
                support_x.append(x)
                support_y.append(new_label)

            for qid in query_ids:
                x, _ = self.base_dataset[qid]
                query_x.append(x)
                query_y.append(new_label)

        return (
            torch.stack(support_x), torch.tensor(support_y),
            torch.stack(query_x), torch.tensor(query_y)
        )
def fewshot_collate_fn(batch):
    support_x, support_y, query_x, query_y = zip(*batch)
    return (
        torch.cat(support_x),
        torch.cat(support_y),
        torch.cat(query_x),
        torch.cat(query_y)
    )
