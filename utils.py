import torch
import torch.nn.functional as F
import torch.nn as nn

class MemoryBankTripletLoss:
    def __init__(self, memory_size=1024, embedding_dim=128):
        self.memory_size = memory_size
        self.historical_memory = torch.randn(memory_size, embedding_dim)
        self.future_memory = torch.randn(memory_size, embedding_dim)  # 未来序列表征
        self.ptr = 0
        
    def update_memory(self, historical_emb, future_emb):
        """更新内存库"""
        batch_size = historical_emb.size(0)
        if self.ptr + batch_size <= self.memory_size:
            self.historical_memory[self.ptr:self.ptr+batch_size] = historical_emb.detach()
            self.future_memory[self.ptr:self.ptr+batch_size] = future_emb.detach()
        else:
            # 环形缓冲区
            remainder = self.memory_size - self.ptr
            self.historical_memory[self.ptr:] = historical_emb[:remainder].detach()
            self.future_memory[self.ptr:] = future_emb[:remainder].detach()
            self.historical_memory[:batch_size-remainder] = historical_emb[remainder:].detach()
            self.future_memory[:batch_size-remainder] = future_emb[remainder:].detach()
        
        self.ptr = (self.ptr + batch_size) % self.memory_size
    
    def compute_loss(self, historical_emb, future_emb, current_batch_size):
        """结合内存库计算loss"""
        # 合并当前batch和内存库
        all_historical = torch.cat([historical_emb, self.historical_memory])
        all_future = torch.cat([future_emb, self.future_memory])
        
        loss = 0
        valid_triplets = 0
        
        # 只对当前batch中的样本计算loss
        for i in range(current_batch_size):
            # 在整个扩展集合中寻找正负样本
            future_sim = F.cosine_similarity(all_future[i].unsqueeze(0), all_future)
            
            # 正样本：未来最相似的（排除自身）
            future_sim[i] = -1
            positive_idx = torch.argmax(future_sim).item()
            
            # 负样本：历史相似但未来不相似
            historical_sim = F.cosine_similarity(all_historical[i].unsqueeze(0), all_historical)
            
            # 找未来不相似但历史相似的样本
            future_dissimilar = future_sim < 0.2  # 未来相似度阈值
            future_dissimilar[i] = False
            future_dissimilar[positive_idx] = False
            
            if future_dissimilar.sum() > 0:
                neg_scores = historical_sim[future_dissimilar]
                hardest_neg_idx = torch.where(future_dissimilar)[0][torch.argmax(neg_scores)]
                
                # 计算triplet loss
                pos_dist = F.pairwise_distance(historical_emb[i], all_historical[positive_idx])
                neg_dist = F.pairwise_distance(historical_emb[i], all_historical[hardest_neg_idx])
                
                loss += F.triplet_margin_loss(historical_emb[i], 
                                            all_historical[positive_idx], 
                                            all_historical[hardest_neg_idx], 
                                            margin=1.0)
                valid_triplets += 1
        
        return loss / valid_triplets if valid_triplets > 0 else 0


class SoftTripletLoss:
    def __call__(self, historical_emb, future_emb, temperature=0.1):
        """
        基于分布匹配的软版本，不依赖具体的三元组样本
        """
        batch_size = historical_emb.size(0)
        
        # 计算未来相似度矩阵 [batch, batch]
        future_sim = F.cosine_similarity(future_emb.unsqueeze(1), 
                                       future_emb.unsqueeze(0), dim=2)
        
        # 计算历史相似度矩阵 [batch, batch]  
        historical_sim = F.cosine_similarity(historical_emb.unsqueeze(1), 
                                           historical_emb.unsqueeze(0), dim=2)
        
        # 未来相似度作为目标分布
        future_target = F.softmax(future_sim / temperature, dim=1)
        
        # 历史相似度作为预测分布
        historical_pred = F.log_softmax(historical_sim / temperature, dim=1)
        
        # KL散度作为loss：让历史相似度分布逼近未来相似度分布
        loss = F.kl_div(historical_pred, future_target, reduction='batchmean')
        
        return loss
    


# 最佳实践组合
class RobustFutureAwareLoss:
    def __init__(self):
        self.memory_bank = MemoryBankTripletLoss(memory_size=512)
        self.soft_loss = SoftTripletLoss()
        
    def __call__(self, historical_emb, future_emb, epoch):
        # 前几轮用软loss稳定训练
        if epoch < 5:
            return self.soft_loss(historical_emb, future_emb)
        
        # 后续轮次引入内存库增强的triplet loss
        future_features = self.compute_future_features(future_emb)
        self.memory_bank.update_memory(historical_emb, future_features)
        
        loss = self.memory_bank.compute_loss(historical_emb, future_features, 
                                           historical_emb.size(0))
        
        # 如果找不到有效triplet，回退到软loss
        if torch.isnan(loss) or loss == 0:
            return self.soft_loss(historical_emb, future_emb)
        
        return loss
