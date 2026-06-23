import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from DAE_ZINB import DAE_ZINB
from cluster import ClusterHead


def calculate_entropy(probabilities):
    epsilon = 1e-10
    return -torch.sum(probabilities * torch.log(probabilities + epsilon), dim=1, keepdim=True)


def _nan2inf(x):
    return torch.where(torch.isnan(x), torch.zeros_like(x) + np.inf, x)


def log_zinb_positive(x, mu, theta, pi, eps=1e-8):
    if theta.ndimension() == 1:
        theta = theta.view(1, theta.size(0))
    softplus_pi = F.softplus(-pi)
    log_theta_eps = torch.log(theta + eps)
    log_theta_mu_eps = torch.log(theta + mu + eps)
    pi_theta_log = -pi + theta * (log_theta_eps - log_theta_mu_eps)
    case_zero = F.softplus(pi_theta_log) - softplus_pi
    case_non_zero = (
        -softplus_pi
        + pi_theta_log
        + x * (torch.log(mu + eps) - log_theta_mu_eps)
        + torch.lgamma(x + theta)
        - torch.lgamma(theta)
        - torch.lgamma(x + 1)
    )
    res = torch.where(x < eps, case_zero, case_non_zero)
    return _nan2inf(-torch.sum(res, dim=1))


class MLP(nn.Module):
    def __init__(self, z_emb_size, dropout_rate):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(z_emb_size, z_emb_size),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
        )

    def forward(self, z_x, z_y):
        return self.mlp(z_x), self.mlp(z_y)


class scURLModel(nn.Module):
    def __init__(self, M1, M2, num_clusters):
        super().__init__()
        self.dae_zinb = DAE_ZINB(
            in_dim=M1, hidden1=500, hidden2=300, hidden3=128,
            z_emb_size=16, dropout_rate=0.1
        )
        self.dae_zinb2 = DAE_ZINB(
            in_dim=M2, hidden1=10, hidden2=256, hidden3=128,
            z_emb_size=16, dropout_rate=0.1
        )
        self.cluster_head = ClusterHead(in_dim=16, num_clusters=num_clusters)
        self.mlp = MLP(z_emb_size=16, dropout_rate=0.1)

    def forward(self, x_rna, x_adt, sf, sf_adt, lambda_ent):
        z_rna = self.dae_zinb.fc_encoder(x_rna)
        z_adt = self.dae_zinb2.fc_encoder(x_adt)

        cluster_logits_rna, cluster_logits_adt, cluster_logits_fusion = self.cluster_head(
            z_rna, z_adt, z_rna + z_adt
        )

        entropy_rna = calculate_entropy(cluster_logits_rna)
        entropy_adt = calculate_entropy(cluster_logits_adt)
        exp_rna = torch.exp(lambda_ent * entropy_rna)
        exp_adt = torch.exp(lambda_ent * entropy_adt)
        sum_exp = exp_rna + exp_adt
        weight_rna = exp_rna / sum_exp
        weight_adt = exp_adt / sum_exp
        z_i = weight_rna * z_rna + weight_adt * z_adt

        latent_zinb = self.dae_zinb.fc_decoder(z_i)
        normalized_x = F.softmax(self.dae_zinb.decoder_scale(latent_zinb), dim=1)
        batch_size = x_rna.size(0)
        sf.resize_(batch_size, 1)
        sf.repeat(1, normalized_x.size(1))
        scale_x = torch.exp(sf) * normalized_x
        theta = torch.exp(self.dae_zinb.decoder_r(latent_zinb))
        pi = self.dae_zinb.dropout(latent_zinb)

        latent_zinb_adt = self.dae_zinb2.fc_decoder(z_i)
        normalized_x_adt = F.softmax(self.dae_zinb2.decoder_scale(latent_zinb_adt), dim=1)
        sf_adt.resize_(batch_size, 1)
        sf_adt.repeat(1, normalized_x_adt.size(1))
        scale_x_adt = torch.exp(sf_adt) * normalized_x_adt
        theta_adt = torch.exp(self.dae_zinb2.decoder_r(latent_zinb_adt))
        pi_adt = self.dae_zinb2.dropout(latent_zinb_adt)

        return (
            z_rna, z_adt, z_i,
            scale_x, theta, pi,
            scale_x_adt, theta_adt, pi_adt,
            cluster_logits_rna, cluster_logits_adt, cluster_logits_fusion,
            weight_rna, weight_adt,
        )
