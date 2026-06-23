
import torch
import numpy as np
from torch import nn
from timm.models.layers import trunc_normal_
from sklearn.cluster import KMeans
from sklearn import metrics
from sklearn.metrics import silhouette_score, normalized_mutual_info_score,adjusted_mutual_info_score
import umap




class ClusterHead(nn.Module):
    def __init__(self, in_dim=16, num_clusters=22):
        super().__init__()
        self.num_clusters = num_clusters
        self.cluster_head_text = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.BatchNorm1d(in_dim),
            nn.ReLU(),
            nn.Linear(in_dim, num_clusters),
            nn.Softmax(dim=1),
        )
        self.cluster_head_image = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.BatchNorm1d(in_dim),
            nn.ReLU(),
            nn.Linear(in_dim, num_clusters),
            nn.Softmax(dim=1),
        )

        self.cluster_head_fusion = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.BatchNorm1d(in_dim),
            nn.ReLU(),
            nn.Linear(in_dim, num_clusters),
            nn.Softmax(dim=1),
        )
        trunc_normal_(self.cluster_head_text[0].weight, std=0.02)
        trunc_normal_(self.cluster_head_text[3].weight, std=0.02)
        trunc_normal_(self.cluster_head_image[0].weight, std=0.02)
        trunc_normal_(self.cluster_head_image[3].weight, std=0.02)

        trunc_normal_(self.cluster_head_fusion[0].weight, std=0.02)
        trunc_normal_(self.cluster_head_fusion[3].weight, std=0.02)


    def forward(self, text, image, fusion):
        logit_text = self.cluster_head_text(text)
        #logit_image = self.cluster_head_image(image)
        logit_image = self.cluster_head_text(image)
        logit_fusion = self.cluster_head_fusion(fusion)
        return logit_text, logit_image, logit_fusion


    def forward_embedding(self, image):
        embedding = self.cluster_head_image[0](image)
        embedding = self.cluster_head_image[1](embedding)
        embedding = self.cluster_head_image[2](embedding)
        embedding = self.cluster_head_image[3](embedding)
        return embedding
    
def ARI_AMI_NMI(label_ground_truth,z_I,z_rna,z_atac):
    classes, label_ground_truth = np.unique(label_ground_truth, return_inverse=True)
    classes = classes.tolist()
    n_clusters = len(classes)

    reducer = umap.UMAP(n_neighbors=15, n_components=2, metric="euclidean")
    emb_scI_umap = reducer.fit_transform(z_I.cpu().detach().numpy())
    emb_scRNA_umap = reducer.fit_transform(z_rna.cpu().detach().numpy())
    emb_scATAC_umap = reducer.fit_transform(z_atac.cpu().detach().numpy())

    # np.savetxt('emb_scRNA_umap.txt', emb_scRNA_umap)
    # sio.savemat('emb_scRNA_umap.mat', {'emb_scRNA_umap': emb_scRNA_umap})

    kmeans = KMeans(n_clusters=n_clusters)
    label_pred_emb_scI_umap = kmeans.fit_predict(emb_scI_umap)
    label_pred_emb_scRNA_umap = kmeans.fit_predict(emb_scRNA_umap)
    label_pred_emb_scATAC_umap = kmeans.fit_predict(emb_scATAC_umap)

    ARI_dae_scI = round(metrics.adjusted_rand_score(label_ground_truth, label_pred_emb_scI_umap), 3)
    #ARI_dae_scRNA = round(metrics.adjusted_rand_score(label_ground_truth, label_pred_emb_scRNA_umap), 3)
    #ARI_dae_scATAC = round(metrics.adjusted_rand_score(label_ground_truth, label_pred_emb_scATAC_umap), 3)

    AMI_z_I = adjusted_mutual_info_score(label_ground_truth, label_pred_emb_scI_umap)
    #SI_z_RNA = silhouette_score(emb_scRNA_umap, label_pred_emb_scRNA_umap)
    #SI_z_ATAC = silhouette_score(emb_scATAC_umap, label_pred_emb_scATAC_umap)

    NMI_z_I = normalized_mutual_info_score(label_ground_truth, label_pred_emb_scI_umap, average_method='max')
    #NMI_z_RNA = normalized_mutual_info_score(label_ground_truth, label_pred_emb_scRNA_umap, average_method='max')
    #NMI_z_ATAC = normalized_mutual_info_score(label_ground_truth, label_pred_emb_scATAC_umap, average_method='max')
    return ARI_dae_scI,AMI_z_I,NMI_z_I