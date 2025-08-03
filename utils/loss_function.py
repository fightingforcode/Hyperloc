import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class ConLoss(nn.Module):
    """
    基于https://github.com/HobbitLong/SupContrast/blob/master/losses.py
    Supervised Contrastive Learning: https://arxiv.org/pdf/2004.11362.pdf.

    但是其也是可以扩展到无监督的对比学习
    It also supports the unsupervised contrastive loss in SimCLR
    """
    def __init__(self, temperature=0.07,
                 base_temperature=0.07,
                 decoupled_mode=False,
                 weighted_alpha=0.1
                 ):
        super(ConLoss, self).__init__()
        self.temperature = temperature
        self.decoupled_mode = decoupled_mode
        self.base_temperature = base_temperature
        self.weighted_alpha = weighted_alpha

    def forward(self, features, labels=None, mask=None):
        """
        Compute loss for model. If both `labels` and `mask` are None,
        it degenerates to SimCLR unsupervised loss:
        https://arxiv.org/pdf/2002.05709.pdf
        """
        device = features.device
        features = F.normalize(features,dim=-1)

        # 根据mask或者label来生成对比学习需要的标记mask
        batch_size = features.shape[0]
        if labels is not None and mask is not None:
            raise ValueError('Cannot define both `labels` and `mask`')
        elif labels is None and mask is None: #这时候就是无监督的对比学习
            mask = torch.eye(batch_size, dtype=torch.float32).to(device)
        elif labels is not None:
            if labels.shape[0] != batch_size:
                raise ValueError('Num of labels does not match num of features')
            mask = torch.matmul(labels, labels.T)  # (batch_size, batch_size)
            mask = (mask > 0).float().to(device)  # 至少共享一个类别的为正样本
        else:
            mask = mask.float().to(device)

        # # compute logits
        anchor_dot_contrast = torch.div(
            torch.matmul(features, features.T),
            self.temperature) # (batch_size, batch_size)
        mask[np.arange(batch_size), np.arange(batch_size)] = 0 # batch_size * batch_size 对角线为0

        # for numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()
        # compute log_prob
        logits_mask = torch.ones_like(mask, device=device) - torch.eye(batch_size, device=device)
        exp_logits = (torch.exp(logits) * logits_mask).sum(1, keepdim=True)
        try:
            assert torch.all(exp_logits > 0)
        except:
            print('exp_logits:',exp_logits)
            print('logits:',logits)
            raise ValueError('exp_logits should be greater than 0')
        if torch.isnan(logits).any() or torch.isinf(logits).any():
            raise ValueError("logits contains NaN or Inf values")

        # compute mean of log-likelihood over positive 公式3
        if self.decoupled_mode:
            '''
            Decoupled Contrastive Learning 
            https://github.com/SY-Xuan/DSCL/blob/72c823bacabc7e09a3656e9047403681eb0ef5c2/dscl/DSCL.py#L208
            '''
            # 公式9的第二部分的计算
            class_weighted = torch.ones_like(mask) * (1.0-self.weighted_alpha) * mask.sum(dim=1, keepdim=True) # 分子部分
            class_weighted = torch.div(class_weighted, torch.where(mask.sum(dim=1, keepdim=True)>1, mask.sum(dim=1, keepdim=True)-1, 1.0)) # 分母部分
            # 在公式9中，如果t=i，那么就不需要考虑公式9的第一部分的计算了，因此下面的就用不到了
            # class_weighted = class_weighted.scatter(1, torch.arange(batch_size).view(-1, 1).to(device), self.weighted_alpha*mask.sum(dim=1))
            logits = logits * class_weighted

        # loss
        log_prob = logits - torch.log(exp_logits + 1e-30)
        mean_log_prob_pos = torch.div((log_prob * mask).sum(1), torch.where(mask.sum(1)!=0, mask.sum(1), 1e-30))
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos.mean()
        return loss



def multilabel_categorical_crossentropy(y_true, y_pred):
    y_pred = (1 - 2 * y_true) * y_pred  # -1 -> pos classes, 1 -> neg classes
    y_pred_neg = y_pred - y_true * 1e12  # mask the pred outputs of pos classes
    y_pred_pos = y_pred - (1 - y_true) * 1e12  # mask the pred outputs of neg classes
    zeros = torch.zeros_like(y_pred[..., :1])
    y_pred_neg = torch.cat([y_pred_neg, zeros], dim=-1)
    y_pred_pos = torch.cat([y_pred_pos, zeros], dim=-1)
    neg_loss = torch.logsumexp(y_pred_neg, dim=-1)
    pos_loss = torch.logsumexp(y_pred_pos, dim=-1)
    return (neg_loss + pos_loss).mean()

class MultiLabelFocalLoss(nn.Module):
    def __init__(self, alpha=0.7, gamma=1.2, reduction='mean'):
        """
        Focal loss for multilabel classification.
        Args:
            alpha (float, optional): Weighting factor for the rare class. Defaults to 0.25.
            gamma (float, optional): Focusing parameter to smooth the easy examples. Defaults to 2.0.
            reduction (str, optional): Specifies the reduction type: 'none' | 'mean' | 'sum'. Defaults to 'mean'.
        """
        super(MultiLabelFocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        """
        Compute the focal loss given the model output (logits) and the ground truth labels.
        Args:
            inputs (torch.Tensor): Logits output by the model (before sigmoid).
            targets (torch.Tensor): Ground truth binary labels (same shape as inputs).

        Returns:
            torch.Tensor: Computed focal loss.
        """
        # Ensure the inputs and targets are the same size
        if inputs.size() != targets.size():
            raise ValueError(f"Target size ({targets.size()}) must be the same as input size ({inputs.size()})")

        # Calculate the binary cross-entropy loss without reduction
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')

        # Calculate probabilities
        probs = torch.sigmoid(inputs)
        # Calculate the modulating factor. For the positive class (targets == 1), this is (1 - p_t)**gamma.
        # For the negative class (targets == 0), this is (p_t)**gamma.
        modulating_factor = (1 - targets) * probs.pow(self.gamma) + targets * (1 - probs).pow(self.gamma)

        # Apply the alpha weighting
        alpha_weight = targets * self.alpha + (1 - targets) * (1 - self.alpha)

        # Compute the focal loss
        focal_loss = alpha_weight * modulating_factor * bce_loss

        # Apply the desired reduction
        if self.reduction == 'mean':
            return torch.mean(focal_loss)
        elif self.reduction == 'sum':
            return torch.sum(focal_loss)
        elif self.reduction == 'none':
            return focal_loss
        else:
            raise ValueError(f"Invalid reduction type '{self.reduction}'. Expected 'none', 'mean', or 'sum'.")


class MultiLabelContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.07, pos_threshold=0.6, neg_threshold=0.1,
                 hard_mining_ratio=0.2, semi_hard_margin=0.1):
        super().__init__()
        self.temperature = temperature
        self.pos_threshold = pos_threshold
        self.neg_threshold = neg_threshold
        self.hard_mining_ratio = hard_mining_ratio  # Hard sample ratio
        self.semi_hard_margin = semi_hard_margin  # Semi-hard sample margin

    def get_hard_negative_samples(self, sim_matrix, neg_mask):
        """Get hard negative samples"""
        if neg_mask.sum() == 0:
            return torch.tensor(0.0, device=sim_matrix.device)

        neg_sim = sim_matrix[neg_mask]
        # Select top k negative samples with highest similarity
        k = int(neg_sim.size(0) * self.hard_mining_ratio)
        k = max(1, min(k, neg_sim.size(0)))  # Ensure k is at least 1 and not exceeding total samples
        hard_negative_sim = torch.topk(neg_sim, k=k).values
        return hard_negative_sim

    def get_hard_positive_samples(self, sim_matrix, pos_mask):
        """Get hard positive samples"""
        if pos_mask.sum() == 0:
            return torch.tensor(0.0, device=sim_matrix.device)

        pos_sim = sim_matrix[pos_mask]
        # Select bottom k positive samples with lowest similarity
        k = int(pos_sim.size(0) * self.hard_mining_ratio)
        k = max(1, min(k, pos_sim.size(0)))  # Ensure k is at least 1 and not exceeding total samples
        hard_positive_sim = torch.topk(pos_sim, k=k, largest=False).values
        return hard_positive_sim

    def get_semi_hard_negative_samples(self, sim_matrix, pos_mask, neg_mask):
        """Get semi-hard negative samples"""
        if pos_mask.sum() == 0 or neg_mask.sum() == 0:
            return torch.tensor(0.0, device=sim_matrix.device)

        # Get minimum similarity of positive pairs
        pos_sim_min = sim_matrix[pos_mask].min()
        neg_sim = sim_matrix[neg_mask]

        # Select negative samples with similarity in range [pos_sim_min - margin, pos_sim_min]
        semi_hard_mask = (neg_sim > (pos_sim_min - self.semi_hard_margin)) & (neg_sim < pos_sim_min)
        semi_hard_sim = neg_sim[semi_hard_mask]

        if semi_hard_sim.size(0) == 0:
            return self.get_hard_negative_samples(sim_matrix, neg_mask)
        return semi_hard_sim

    def forward(self, features, labels):
        labels = labels.float()
        features = F.normalize(features, dim=1)
        batch_size = features.shape[0]

        # Calculate label Jaccard similarity
        label_sim = torch.matmul(labels, labels.T)
        label_sum = labels.sum(1, keepdim=True) + labels.sum(1, keepdim=True).T
        label_sim = label_sim / (label_sum - label_sim + 1e-6)

        # Feature similarity
        sim_matrix = torch.matmul(features, features.T) / self.temperature
        # Numerical stability processing
        sim_matrix = torch.clamp(sim_matrix, min=-50, max=50)

        eye_mask = ~torch.eye(batch_size, device=features.device, dtype=torch.bool)

        # Calculate positive sample mask and negative sample mask
        pos_mask = (label_sim > self.pos_threshold) & eye_mask
        neg_mask = (label_sim < self.neg_threshold) & eye_mask

        # Calculate hard positive sample loss
        pos_loss = 0
        if pos_mask.sum() > 0:
            hard_positive_sim = self.get_hard_positive_samples(sim_matrix, pos_mask)
            pos_loss = torch.log(1 + torch.exp(-hard_positive_sim)).mean()

        # Calculate hard negative sample loss (including semi-hard samples)
        neg_loss = 0
        if neg_mask.sum() > 0:
            # Get semi-hard negative samples
            semi_hard_sim = self.get_semi_hard_negative_samples(sim_matrix, pos_mask, neg_mask)
            if semi_hard_sim.numel() > 0:
                neg_loss = torch.log(1 + torch.exp(semi_hard_sim)).mean()
            else:
                # If no suitable semi-hard samples, use hard negative samples
                hard_negative_sim = self.get_hard_negative_samples(sim_matrix, neg_mask)
                neg_loss = torch.log(1 + torch.exp(hard_negative_sim)).mean()

        # Sample count weighting
        num_pos = pos_mask.sum()
        num_neg = neg_mask.sum()
        if num_pos > 0 and num_neg > 0:
            pos_weight = num_neg / (num_pos + num_neg)
            neg_weight = num_pos / (num_pos + num_neg)
            total_loss = pos_weight * pos_loss + neg_weight * neg_loss
        else:
            total_loss = pos_loss + neg_loss

        return total_loss.mean()

class FocalDiceLoss(nn.Module):
    """ Multi-label focal-dice loss """

    def __init__(self, p_pos=2, p_neg=2, clip_pos=0.7, clip_neg=0.5, pos_weight=0.3, reduction='mean'):
        super(FocalDiceLoss, self).__init__()
        self.p_pos = p_pos
        self.p_neg = p_neg
        self.reduction = reduction
        self.clip_pos = clip_pos
        self.clip_neg = clip_neg
        self.pos_weight = pos_weight

    def forward(self, input, target):
        assert input.shape[0] == target.shape[0], "predict & target batch size don't match"
        predict = nn.Sigmoid()(input)
        # predict = input
        predict = predict.contiguous().view(predict.shape[0], -1)
        target = target.contiguous().view(target.shape[0], -1)

        xs_pos = predict
        p_pos = predict
        if self.clip_pos is not None and self.clip_pos >= 0:
            m_pos = (xs_pos + self.clip_pos).clamp(max=1)
            p_pos = torch.mul(m_pos, xs_pos)
        num_pos = torch.sum(torch.mul(p_pos, target), dim=1)  # dim=1 sum by row
        den_pos = torch.sum(p_pos.pow(self.p_pos) + target.pow(self.p_pos), dim=1)

        xs_neg = 1 - predict
        p_neg = 1 - predict
        if self.clip_neg is not None and self.clip_neg >= 0:
            m_neg = (xs_neg + self.clip_neg).clamp(max=1)
            p_neg = torch.mul(m_neg, xs_neg)
        num_neg = torch.sum(torch.mul(p_neg, (1 - target)), dim=1)
        den_neg = torch.sum(p_neg.pow(self.p_neg) + (1 - target).pow(self.p_neg), dim=1)

        loss_pos = 1 - (2 * num_pos) / den_pos
        loss_neg = 1 - (2 * num_neg) / den_neg
        loss = loss_pos * self.pos_weight + loss_neg * (1 - self.pos_weight)

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        elif self.reduction == 'none':
            return loss
        else:
            raise Exception('Unexpected reduction {}'.format(self.reduction))