import numpy as np
import torch
import torch.nn.functional as F

from data_utils import mine_nearest_neighbors
from loss_utils import DistillLoss, consistency_loss, entropy
from models import log_zinb_positive


def _cluster_level_contrast(P_a, P_b, tau):
    A = F.normalize(P_a.transpose(0, 1).contiguous(), p=2, dim=1)
    B = F.normalize(P_b.transpose(0, 1).contiguous(), p=2, dim=1)
    S_cross = A @ B.transpose(0, 1) / tau
    S_intra = A @ A.transpose(0, 1) / tau

    K = S_cross.size(0)
    losses = []
    for k in range(K):
        intra_neg = torch.cat([S_intra[k, :k], S_intra[k, k + 1:]], dim=0)
        cross_all = S_cross[k, :]
        cat_scores = torch.cat([intra_neg, cross_all], dim=0)
        target_idx = (K - 1) + k
        losses.append(-F.log_softmax(cat_scores, dim=0)[target_idx])
    return torch.stack(losses).mean()


def cla_loss(cluster_logits_a, cluster_logits_b, tau_cla=0.5, lambda_reg=1.0):
    P_a = F.softmax(cluster_logits_a, dim=1)
    P_b = F.softmax(cluster_logits_b, dim=1)

    L_ab = _cluster_level_contrast(P_a, P_b, tau_cla)
    L_ba = _cluster_level_contrast(P_b, P_a, tau_cla)

    q_a = P_a.mean(dim=0)
    q_b = P_b.mean(dim=0)
    L_reg = (q_a * q_a.clamp_min(1e-12).log()).sum() + (
        q_b * q_b.clamp_min(1e-12).log()
    ).sum()
    return L_ab + L_ba + lambda_reg * L_reg


def train_one_epoch(model, dataloader, optimizer, lambda_ent, device, params, distill_loss_fn):
    model.train()
    total_loss_batch = 0.0

    tau_cla = getattr(params, "tau_cla", params.tau if hasattr(params, "tau") else 0.5)
    lambda_reg = getattr(params, "lambda_reg", 1.0)
    w_cla = getattr(params, "w_cla", 1.0)

    for batch_x_rna, batch_x_adt, batch_x_rnaraw, batch_x_adtraw, batch_sf, batch_sf_adt in dataloader:
        (
            z_rna, z_adt, z_i,
            scale_x, theta, pi,
            scale_x_adt, theta_adt, pi_adt,
            cluster_logits_rna, cluster_logits_adt, _,
            _, _,
        ) = model(batch_x_rna, batch_x_adt, batch_sf, batch_sf_adt, lambda_ent=lambda_ent)

        loss_zinb = torch.mean(log_zinb_positive(batch_x_rna, scale_x, theta, pi))
        loss_zinb2 = torch.mean(log_zinb_positive(batch_x_adtraw, scale_x_adt, theta_adt, pi_adt))

        q_x, q_y = model.mlp(z_rna, z_adt)
        z_rna_norm = F.normalize(q_x, p=2, dim=1)
        z_adt_norm = F.normalize(q_y, p=2, dim=1)
        S = torch.mm(z_rna_norm, z_adt_norm.t()) / params.tau
        labels = torch.arange(z_rna.size(0)).to(device)
        loss_cl = (F.cross_entropy(S, labels) + F.cross_entropy(S.t(), labels)) / 2

        loss_cla = cla_loss(cluster_logits_rna, cluster_logits_adt, tau_cla=tau_cla, lambda_reg=lambda_reg)

        with torch.no_grad():
            model.eval()
            indices_rna = mine_nearest_neighbors(z_rna, topk=params.topK).cpu().numpy()
            indices_adt = mine_nearest_neighbors(z_adt, topk=params.topK).cpu().numpy()
            neighbor_indices_rna = np.array([
                np.random.choice(row, size=1, replace=False)[0] for row in indices_rna
            ])
            neighbor_indices_adt = np.array([
                np.random.choice(row, size=1, replace=False)[0] for row in indices_adt
            ])
            neighbor_rna = z_rna[neighbor_indices_rna]
            neighbor_adt = z_adt[neighbor_indices_adt]
            neigh_logit_rna, neigh_logit_adt, _ = model.cluster_head(
                neighbor_rna, neighbor_adt, z_i[neighbor_indices_rna]
            )

        model.train()
        loss_consistency = consistency_loss(cluster_logits_rna, cluster_logits_adt)
        loss_distill = distill_loss_fn(cluster_logits_rna, neigh_logit_adt) + distill_loss_fn(
            cluster_logits_adt, neigh_logit_rna
        )
        loss_entropy = entropy(cluster_logits_rna) + entropy(cluster_logits_adt)

        total_loss = (
            10 * loss_zinb
            + 10 * loss_zinb2
            + 0.1 * loss_cl
            + 10 * loss_distill
            + loss_consistency
            - 5 * loss_entropy
            + w_cla * loss_cla
        )

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        total_loss_batch += total_loss.item()

    return total_loss_batch / len(dataloader)
