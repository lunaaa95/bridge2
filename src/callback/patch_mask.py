"""
Faiss安装说明：
- CPU版本：pip install faiss-cpu
- GPU版本：pip install faiss-gpu（需要CUDA支持）
- 注意：faiss-cpu和faiss-gpu不能同时安装，只能安装其中一个
- 如果只需要CPU版本，安装faiss-cpu即可
- 如果需要GPU加速，安装faiss-gpu（会自动回退到CPU如果GPU不可用）
"""

import torch
import numpy as np
from sklearn.cluster import KMeans
from torch import nn
import torch.nn.functional as F
import time
try:
    import faiss
    FAISS_AVAILABLE = True
    # 检查是否支持GPU
    try:
        faiss.StandardGpuResources()
        FAISS_GPU_AVAILABLE = True
    except:
        FAISS_GPU_AVAILABLE = False
except ImportError:
    FAISS_AVAILABLE = False
    FAISS_GPU_AVAILABLE = False
    print("Warning: faiss not available. Please install faiss-cpu or faiss-gpu.")

from .core import Callback

# Cell
class PatchCB(Callback):

    def __init__(self, patch_len, stride ):
        """
        Callback used to perform patching on the batch input data
        Args:
            patch_len:        patch length
            stride:           stride
        """
        self.patch_len = patch_len
        self.stride = stride

    def before_forward(self): self.set_patch()
       
    def set_patch(self):
        """
        take xb from learner and convert to patch: [bs x seq_len x n_vars] -> [bs x num_patch x n_vars x patch_len]
        """
        xb_patch, num_patch = create_patch(self.xb, self.patch_len, self.stride)    # xb: [bs x seq_len x n_vars]
        # learner get the transformed input
        self.learner.xb = xb_patch                              # xb_patch: [bs x num_patch x n_vars x patch_len]           

class PsudoLablelMaskCB(Callback):
    # 将输入的时序数据根据未来预测值y进行聚类，产生聚类伪标签, 并更新Dataloader中的batch数据结构为(xb, yb, labels)
    def __init__(self, n_clusters=100, alpha=10, use_model_encoding=False, 
                 pretrained_model=None, patch_len=None, stride=None):
        """
        Callback used to generate pseudo labels based on clustering of future values
        Args:
            n_clusters:            number of clusters for k-means
            alpha:                 weight of pseudo label loss
            use_model_encoding:    if True, use pretrained model to encode y before clustering; 
                                   if False, use original method (direct KMeans on y)
            pretrained_model_path: path to pretrained model (required if use_model_encoding=True)
            patch_len:             patch length for encoding (required if use_model_encoding=True)
            stride:                stride for patching (required if use_model_encoding=True)
        """
        self.n_clusters = n_clusters
        self.alpha = alpha
        self.use_model_encoding = use_model_encoding
        self.encode_model = pretrained_model
        self.patch_len = patch_len
        self.stride = stride

    def before_fit(self):
        if self.use_model_encoding:
            # 使用模型编码方法
            self._generate_labels_with_model_encoding()
        else:
            # 使用原来的方法：直接对y进行KMeans聚类
            self._generate_labels_original()
        
        self.learner.loss_func = self._loss        
        device = self.learner.device

    def _generate_labels_original(self):
        """方法1：直接对y进行KMeans聚类"""
        all_y = []
        for batch in self.dls.train:
            _, yb = batch
            all_y.append(yb.cpu().numpy())
        all_y = np.concatenate(all_y, axis=0)
        all_y = all_y.reshape(all_y.shape[0], -1)
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=0).fit(all_y)
        del all_y
        self.kmeans = kmeans  # 保存kmeans模型用于后续predict
        self.labels = kmeans.labels_
        # 将簇心作为伪标签分配给每个样本，并更新dataloader
        # 注意：由于dataloader顺序可能变化，应该对每个batch的yb进行predict
        new_train_batches = []
        for batch in self.dls.train:
            xb, yb = batch
            batch_size = yb.shape[0]
            # 对当前batch的yb进行reshape并predict
            yb_reshaped = yb.cpu().numpy().reshape(batch_size, -1)
            batch_labels = kmeans.predict(yb_reshaped)
            batch_labels = torch.tensor(batch_labels, device=yb.device)
            new_train_batches.append((xb, yb, batch_labels))
        self.dls.train = new_train_batches

        # 为验证集生成伪标签（使用相同的KMeans模型）
        new_valid_batches = []
        for batch in self.dls.valid:
            xb, yb = batch
            batch_size = yb.shape[0]
            yb_reshaped = yb.cpu().numpy().reshape(batch_size, -1)
            batch_labels = kmeans.predict(yb_reshaped)
            batch_labels = torch.tensor(batch_labels, device=yb.device)
            new_valid_batches.append((xb, yb, batch_labels))
        self.dls.valid = new_valid_batches

    def _generate_labels_with_model_encoding(self):
        # 使用pretrained model对y进行编码
        self.encode_model.eval()
        all_y = []
        for batch in self.dls.train:
            _, yb = batch
            yb_ = yb.unfold(dimension=1, size=self.patch_len, step=self.stride)
            yb_ = yb_.cuda()
            encoded_y = self.encode_model(yb_)
            encoded_y = encoded_y.cpu().numpy()
            all_y.append(encoded_y)
        all_y = np.concatenate(all_y, axis=0)
        all_y = all_y.reshape(all_y.shape[0], -1)

        kmeans = KMeans(n_clusters=self.n_clusters, random_state=0).fit(all_y)
        del all_y

        self.kmeans = kmeans  # 保存kmeans模型用于后续predict
        self.labels = kmeans.labels_
        # 将簇心作为伪标签分配给每个样本，并更新dataloader
        # 注意：由于dataloader顺序可能变化，应该对每个batch的yb进行predict
        new_train_batches = []
        for batch in self.dls.train:
            xb, yb = batch
            yb_ = yb.unfold(dimension=1, size=self.patch_len, step=self.stride)
            yb_ = yb_.cuda()
            encoded_yb = self.encode_model(yb_)
            # 对当前batch的yb进行reshape并predict
            yb_reshaped = encoded_yb.cpu().numpy().reshape(encoded_yb.shape[0], -1)
            batch_labels = kmeans.predict(yb_reshaped)
            batch_labels = torch.tensor(batch_labels, device=encoded_yb.device)
            new_train_batches.append((xb, yb, batch_labels))
        self.dls.train = new_train_batches

        # 为验证集生成伪标签（使用相同的KMeans模型）
        new_valid_batches = []
        for batch in self.dls.valid:
            xb, yb = batch
            yb_ = yb.unfold(dimension=1, size=self.patch_len, step=self.stride)
            yb_ = yb_.cuda()
            encoded_yb = self.encode_model(yb_)
            yb_reshaped = encoded_yb.cpu().numpy().reshape(encoded_yb.shape[0], -1)
            batch_labels = kmeans.predict(yb_reshaped)
            batch_labels = torch.tensor(batch_labels, device=encoded_yb.device)
            new_valid_batches.append((xb, yb, batch_labels))
        self.dls.valid = new_valid_batches


    def _loss(self, preds, targets, labels):
        base_loss = self.rec_loss(preds, targets)
        label_loss = self.square_loss(preds, labels)
        loss = base_loss 
        # 确保所有损失都是标量
        if base_loss.dim() > 0:
            base_loss = base_loss.mean()
        if label_loss.dim() > 0:
            label_loss = label_loss.mean()
            
        loss = base_loss - self.alpha * label_loss
        # print(f"base_loss: {base_loss}, label_loss: {label_loss}, weighted_label_loss: {self.alpha * label_loss}\n{'-'*10}")
        
        # 最终检查确保loss是标量
        if loss.dim() > 0:
            loss = loss.mean()
        return loss

    
    def rec_loss(self, preds, target):
        """
        preds:   [bs x num_patch x n_vars x patch_len]
        targets: [bs x num_patch x n_vars x patch_len] 
        """
        loss = (preds - target) ** 2
        loss = loss.mean(dim=-1)
        loss = (loss * self.learner.mask).sum() / self.learner.mask.sum()
        return loss
    

    def square_loss(self, x, label):
        label_list = torch.unique(label).tolist()
        if len(label_list) == 1:
            return torch.tensor(0.0)  # 返回标量
        
        # 创建类别掩码
        masks = []
        for i in label_list:
            mask = (label == i)
            masks.append(mask)
        
        # 计算每个类别的平均特征
        feature_mat = []
        for mask in masks:
            if mask.sum() > 0:  # 确保有样本
                class_feat = x[mask]
                mean_feat = torch.mean(class_feat, dim=0)
                norm_feat = mean_feat / (torch.norm(mean_feat, p=2) + 1e-8)  # 防止除零
                feature_mat.append(norm_feat)
        
        # 计算类别间的距离
        total_loss = torch.tensor(0.0)
        count = 0
        
        for i in range(len(feature_mat)):
            for j in range(i + 1, len(feature_mat)):
                diff = feature_mat[j] - feature_mat[i]
                distance = torch.sum(diff * diff)  # L1距离的平方
                total_loss = total_loss + distance
                count += 1
        
        # 返回平均距离，如果是标量就直接返回
        if count > 0:
            return total_loss / count
        else:
            return torch.tensor(0.0)



class PatchMaskCB(Callback):
    def __init__(self, patch_len, stride, mask_ratio,
                        mask_when_pred:bool=False):
        """
        Callback used to perform the pretext task of reconstruct the original data after a binary mask has been applied.
        Args:
            patch_len:        patch length
            stride:           stride
            mask_ratio:       mask ratio
        """
        self.patch_len = patch_len
        self.stride = stride
        self.mask_ratio = mask_ratio        

    def before_fit(self):
        # overwrite the predefined loss function. if PsudoLabelMaskCB, will be overwritten again.
        self.learner.loss_func = self._loss        
        device = self.learner.device       
 
    def before_forward(self): self.patch_masking()
        
    def patch_masking(self):
        """
        xb: [bs x seq_len x n_vars] -> [bs x num_patch x n_vars x patch_len]
        """
        xb_patch, num_patch = create_patch(self.xb, self.patch_len, self.stride)    # xb_patch: [bs x num_patch x n_vars x patch_len]
        xb_mask, _, self.mask, _ = random_masking(xb_patch, self.mask_ratio)   # xb_mask: [bs x num_patch x n_vars x patch_len]
        self.mask = self.mask.bool()    # mask: [bs x num_patch x n_vars]
        self.learner.xb = xb_mask       # learner.xb: masked 4D tensor    
        self.learner.yb = xb_patch      # learner.yb: non-masked 4d tensor
        self.learner.mask = self.mask
 
    def _loss(self, preds, target):        
        """
        preds:   [bs x num_patch x n_vars x patch_len]
        targets: [bs x num_patch x n_vars x patch_len] 
        """
        loss = (preds - target) ** 2
        loss = loss.mean(dim=-1)
        loss = (loss * self.mask).sum() / self.mask.sum()
        return loss


def create_patch(xb, patch_len, stride):
    """
    xb: [bs x seq_len x n_vars]
    """
    seq_len = xb.shape[1]
    num_patch = (max(seq_len, patch_len)-patch_len) // stride + 1
    tgt_len = patch_len  + stride*(num_patch-1)
    s_begin = seq_len - tgt_len
        
    xb = xb[:, s_begin:, :]                                                    # xb: [bs x tgt_len x nvars]
    xb = xb.unfold(dimension=1, size=patch_len, step=stride)                 # xb: [bs x num_patch x n_vars x patch_len]
    return xb, num_patch


class Patch(nn.Module):
    def __init__(self,seq_len, patch_len, stride):
        super().__init__()
        self.seq_len = seq_len
        self.patch_len = patch_len
        self.stride = stride
        self.num_patch = (max(seq_len, patch_len)-patch_len) // stride + 1
        tgt_len = patch_len  + stride*(self.num_patch-1)
        self.s_begin = seq_len - tgt_len

    def forward(self, x):
        """
        x: [bs x seq_len x n_vars]
        """
        x = x[:, self.s_begin:, :]
        x = x.unfold(dimension=1, size=self.patch_len, step=self.stride)                 # xb: [bs x num_patch x n_vars x patch_len]
        return x


def random_masking(xb, mask_ratio):
    # xb: [bs x num_patch x n_vars x patch_len]
    bs, L, nvars, D = xb.shape
    x = xb.clone()
    
    len_keep = int(L * (1 - mask_ratio))
        
    noise = torch.rand(bs, L, nvars,device=xb.device)  # noise in [0, 1], bs x L x nvars
        
    # sort noise for each sample
    ids_shuffle = torch.argsort(noise, dim=1)  # ascend: small is keep, large is remove
    ids_restore = torch.argsort(ids_shuffle, dim=1)                                     # ids_restore: [bs x L x nvars]

    # keep the first subset
    ids_keep = ids_shuffle[:, :len_keep, :]                                              # ids_keep: [bs x len_keep x nvars]         
    x_kept = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, 1, D))     # x_kept: [bs x len_keep x nvars  x patch_len]
   
    # removed x
    x_removed = torch.zeros(bs, L-len_keep, nvars, D, device=xb.device)                 # x_removed: [bs x (L-len_keep) x nvars x patch_len]
    x_ = torch.cat([x_kept, x_removed], dim=1)                                          # x_: [bs x L x nvars x patch_len]

    # combine the kept part and the removed one
    x_masked = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1,1,1,D)) # x_masked: [bs x num_patch x nvars x patch_len]

    # generate the binary mask: 0 is keep, 1 is remove
    mask = torch.ones([bs, L, nvars], device=x.device)                                  # mask: [bs x num_patch x nvars]
    mask[:, :len_keep, :] = 0
    # unshuffle to get the binary mask
    mask = torch.gather(mask, dim=1, index=ids_restore)                                  # [bs x num_patch x nvars]
    return x_masked, x_kept, mask, ids_restore


def random_masking_3D(xb, mask_ratio):
    # xb: [bs x num_patch x dim]
    bs, L, D = xb.shape
    x = xb.clone()
    
    len_keep = int(L * (1 - mask_ratio))
        
    noise = torch.rand(bs, L, device=xb.device)  # noise in [0, 1], bs x L
        
    # sort noise for each sample
    ids_shuffle = torch.argsort(noise, dim=1)  # ascend: small is keep, large is remove
    ids_restore = torch.argsort(ids_shuffle, dim=1)                                     # ids_restore: [bs x L]

    # keep the first subset
    ids_keep = ids_shuffle[:, :len_keep]                                                 # ids_keep: [bs x len_keep]         
    x_kept = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))        # x_kept: [bs x len_keep x dim]
   
    # removed x
    x_removed = torch.zeros(bs, L-len_keep, D, device=xb.device)                        # x_removed: [bs x (L-len_keep) x dim]
    x_ = torch.cat([x_kept, x_removed], dim=1)                                          # x_: [bs x L x dim]

    # combine the kept part and the removed one
    x_masked = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1,1,D))    # x_masked: [bs x num_patch x dim]

    # generate the binary mask: 0 is keep, 1 is remove
    mask = torch.ones([bs, L], device=x.device)                                          # mask: [bs x num_patch]
    mask[:, :len_keep] = 0
    # unshuffle to get the binary mask
    mask = torch.gather(mask, dim=1, index=ids_restore)                                  # [bs x num_patch]
    return x_masked, x_kept, mask, ids_restore

class SimpleEffectiveBridgeCB(PatchMaskCB):
    """简单有效的桥接方法：只使用KL散度对齐分布"""
    
    def __init__(self, patch_len, stride, mask_ratio, 
                 bridge_weight=0.3, temperature=0.5, 
                 adaptive_weight=False, adaptive_momentum=0.9):
        super().__init__(patch_len, stride, mask_ratio)
        self.bridge_weight = bridge_weight
        self.temperature = temperature
        self.adaptive_weight = adaptive_weight
        self.adaptive_momentum = adaptive_momentum  # 用于平滑权重变化
        self.future_patch = None  # 初始化future_patch属性
        self.current_adaptive_weight = bridge_weight  # 当前使用的自适应权重
        
    def before_fit(self):
        """重写before_fit，确保使用正确的loss函数"""
        super().before_fit()  # 调用父类方法设置masking等
        # 重写loss_func为_combined_loss
        self.learner.loss_func = self._combined_loss
        
    def before_forward(self):
        """重写before_forward，保存原始yb作为future数据，然后调用父类的patch_masking"""
        # 在patch_masking之前，保存原始的yb作为future数据
        # 因为patch_masking会修改yb为patch格式（用于重构目标）
        if hasattr(self.learner, 'labels') and self.learner.labels is not None:
            # 数据加载器提供了3个元素，使用第三个元素作为future数据
            future_data = self.learner.labels  # [bs x future_len x n_vars]
        elif hasattr(self.learner, 'yb') and self.learner.yb is not None:
            # 数据加载器只提供了2个元素，使用原始的yb作为future数据
            # 注意：此时yb还是原始格式 [bs x seq_len x n_vars]
            future_data = self.learner.yb
        else:
            # 如果都没有，设置为None（会在_combined_loss中处理）
            self.future_patch = None
            super().before_forward()
            return
        
        # 将future数据转换为patch格式
        self.future_patch, _ = create_patch(future_data, self.patch_len, self.stride)
        # future_patch: [bs x num_patch x n_vars x patch_len]
        
        # 调用父类的before_forward，它会调用父类的patch_masking
        super().before_forward()
        
    def _bridge_loss_simple(self, historical_emb, future_emb):
        """简单有效的桥接损失：KL散度对齐分布"""
        batch_size = historical_emb.size(0)
        
        if batch_size < 2:
            return torch.tensor(0.0, device=historical_emb.device)
        
        # Flatten and normalize
        hist_flat = historical_emb.flatten(start_dim=1)
        fut_flat = future_emb.flatten(start_dim=1)
        
        hist_norm = F.normalize(hist_flat, p=2, dim=1)
        fut_norm = F.normalize(fut_flat, p=2, dim=1)
        
        # 相似度矩阵
        hist_sim = torch.mm(hist_norm, hist_norm.t())
        fut_sim = torch.mm(fut_norm, fut_norm.t())
        
        # 应用温度缩放（关键！）
        hist_dist = F.log_softmax(hist_sim / self.temperature, dim=1)
        fut_dist = F.softmax(fut_sim / self.temperature, dim=1).detach()
        
        # KL散度损失
        loss = F.kl_div(hist_dist, fut_dist, reduction='batchmean')
        
        return loss
    
    def _compute_adaptive_weight(self, reconstruction_loss, bridge_loss):
        """
        根据两个损失的相对大小计算自适应权重
        确保reconstruction_loss占主导，bridge_loss作为正则项保持较小权重
        """
        # 避免除零，添加小的epsilon
        eps = 1e-8
        
        with torch.no_grad():
            # 计算损失比例：reconstruction_loss / bridge_loss
            loss_ratio = reconstruction_loss / (bridge_loss + eps)
            
            # 策略：bridge_loss作为正则项，权重应该保持较小
            # 如果bridge_loss相对较大（loss_ratio小），减少bridge_weight
            # 如果reconstruction_loss相对较大（loss_ratio大），可以稍微增加bridge_weight，但不要太多
            # 使用更温和的调整策略，确保bridge_weight始终作为正则项
            
            # 当loss_ratio > 1时（reconstruction_loss占主导），稍微增加权重
            # 当loss_ratio < 1时（bridge_loss相对较大），减少权重
            # 使用tanh函数进行平滑调整，范围在[-0.3, 0.3]之间
            adjustment_factor = torch.tanh(torch.log(loss_ratio + eps)) * 0.3
            
            # 计算调整后的权重，但限制在合理范围内
            adaptive_weight = self.bridge_weight * (1.0 + adjustment_factor)
            
            # 限制权重范围：确保bridge_weight始终作为正则项（不超过原始权重的2倍）
            adaptive_weight = torch.clamp(adaptive_weight, 
                                         min=self.bridge_weight * 0.1, 
                                         max=self.bridge_weight * 2.0)
            
            # 使用指数移动平均平滑权重变化
            self.current_adaptive_weight = (
                self.adaptive_momentum * self.current_adaptive_weight + 
                (1 - self.adaptive_momentum) * adaptive_weight.item()
            )
        return self.current_adaptive_weight
    
    def _combined_loss(self, preds, target):
        # 重构损失
        reconstruction_loss = super()._loss(preds, target)
        
        # 计算桥接损失
        historical_emb = self.learner.model.backbone(self.learner.xb)
        future_emb = self.learner.model.backbone(self.learner.yb)
        bridge_loss = self._bridge_loss_simple(historical_emb, future_emb)
        
        # 根据是否启用自适应权重来选择权重
        if self.adaptive_weight:
            effective_weight = self._compute_adaptive_weight(reconstruction_loss, bridge_loss)
        else:
            effective_weight = self.bridge_weight
        
        # 组合损失
        total_loss = reconstruction_loss + effective_weight * bridge_loss
        return total_loss

if __name__ == "__main__":
    bs, L, nvars, D = 2,20,4,5
    xb = torch.randn(bs, L, nvars, D)
    xb_mask, _, mask, ids_restore = random_masking(xb, mask_ratio=0.5)
    breakpoint()
