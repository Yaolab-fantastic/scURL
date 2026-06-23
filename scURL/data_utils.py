import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


def mine_nearest_neighbors(features, topk=50):
    features = F.normalize(features.to(torch.float32), p=2, dim=1)
    similarity_matrix = torch.mm(features, features.t())
    _, indices = torch.topk(similarity_matrix, k=topk + 1, dim=1)
    return indices[:, 1:]


class NeighborsDataset(Dataset):
    def __init__(self, dataset_text, dataset_image, indices_text, indices_image):
        super().__init__()
        self.dataset_text = dataset_text
        self.dataset_image = dataset_image
        self.indices_text = indices_text
        self.indices_image = indices_image

    def __len__(self):
        return len(self.dataset_text)

    def __getitem__(self, index):
        anchor_text = self.dataset_text[index]
        anchor_image = self.dataset_image[index]
        neighbor_text = self.dataset_text[self.indices_text[index]]
        neighbor_image = self.dataset_image[self.indices_image[index]]
        return anchor_text, anchor_image, neighbor_text, neighbor_image
