import torch
import numpy as np
import torch.nn as nn
from hyptorch.nn import ToPoincare
from hyptorch.pmath import poincare_mean, dist_matrix
from util.dist import cos_sim

import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from matplotlib.colors import Normalize
from datetime import datetime

class CIA(nn.Module):
    def __init__(self, k_way, n_shot, query, feat_dim=512):
        super().__init__()
        self.loss_fn = torch.nn.NLLLoss()

        self.k = k_way
        self.n = n_shot
        self.query = query
        self.to_qk = nn.Linear(feat_dim, 2 * feat_dim)
        self.feat_dim = feat_dim
        self.K1 = 13
        self.K2 = 2

        self.support_weight = nn.Sequential(nn.Linear(self.K1 + 1, 16),
                                            nn.ReLU(),
                                            nn.Linear(16, self.K1 + 1),
                                            nn.Softmax(-1))

        self.query_weight = nn.Sequential(nn.Linear(self.K2 + 1, 16),
                                          nn.ReLU(),
                                          nn.Linear(16, self.K2 + 1),
                                          nn.Softmax(-1))

    def self_interaction(self, v):

        feat = self.to_qk(v)
        q, k = torch.split(feat, self.feat_dim, -1)

        # === get R matrix ===
        R_mat = torch.bmm(q.unsqueeze(-1), k.unsqueeze(1))
        R_mat = nn.functional.softmax(R_mat, 1)
        # ====================

        final_feat = torch.bmm(v.unsqueeze(1), R_mat).squeeze(1) + v
        return final_feat

    def cross_fusion(self, feat):
        support = feat[:self.k]
        queries = feat[self.k:]

        # dist=torch.cdist(support,queries)
        sim = cos_sim(support, queries)
        dist = -sim

        # == obtain fused support ==
        index = torch.argsort(dist, -1)[:, :self.K1]
        support_num, _ = index.shape
        cat_support = queries[index.reshape(-1), :].reshape(support_num, self.K1, -1)
        cat_support = torch.cat([support.unsqueeze(1), cat_support], 1).permute(0, 2, 1)
        support_weight = self.support_weight(cat_support)
        support_feat = torch.sum(cat_support * support_weight, -1)
        # ===========================

        # == obtain fused query ==
        dist = dist.permute(1, 0)
        index = torch.argsort(dist, -1)[:, :self.K2]
        query_num, _ = index.shape
        cat_query = support[index.reshape(-1), :].reshape(query_num, self.K2, -1)
        cat_query = torch.cat([queries.unsqueeze(1), cat_query], 1).permute(0, 2, 1)
        query_weight = self.query_weight(cat_query)
        query_feat = torch.sum(query_weight * cat_query, -1)
        # =========================

        return torch.cat([support_feat, query_feat])

    def get_dist(self, prototype, queries):
        # support=feat[:self.n*self.k]
        # queries=feat[self.n*self.k:]

        # prototype=support.reshape(self.k,self.n,-1).mean(1)
        distance = torch.cdist(queries.unsqueeze(0), prototype.unsqueeze(0)).squeeze(0)
        return distance

    def forward(self, sample_inpt):
        support, query = sample_inpt[:self.n * self.k], sample_inpt[self.n * self.k:]
        proto = support.reshape(self.k, self.n, -1).mean(1)
        sample_inpt = torch.cat([proto, query])

        feat =self.cross_fusion(self.self_interaction(sample_inpt))
        return feat


class hyperproto(nn.Module):
    def __init__(self, k_way, n_shot, query, c=0.02, train_c=False, train_x=False, temperature=1):  # c=0.02为最佳
        super().__init__()
        self.loss_fn = nn.CrossEntropyLoss()
        # self.loss_fn = torch.nn.NLLLoss()
        self.temperature = temperature

        self.k = k_way
        self.n = n_shot
        self.query = query
        self.CIA=CIA(k_way,n_shot,query)
        self.c=c

    def get_dist(self, feat,label):
        self.e2p = ToPoincare(self.c, train_c=False, train_x=False)  # 5shot 采用0.005,1shot 采用0.01

        support = feat[:self.k]  # 25*512
        queries = feat[self.k:]  # 50*512


        support_p = self.e2p(support)
        queries_p = self.e2p(queries)  # 50*512

        #散点图可视化
        #start_tsne(feat,label)

        proto_p=support_p

        distance_p = dist_matrix(queries_p, proto_p, c=self.c) / self.temperature  # 50*5

        return distance_p

    def forward(self, feat, label):

        feat= self.CIA(feat)

        dist = self.get_dist(feat,label)


        y_pred = (-dist).softmax(1)
        log_p_y = (-dist).log_softmax(dim=1)

        # 热力图可视化
        #start_heatmap(dist)


        loss = self.loss_fn(log_p_y, label[1].to(feat.device))

        return y_pred, loss

def start_tsne(feat,label):
    print("正在进行散点图可视化...")
    feat = feat.cpu().numpy()
    S_label = np.array(label[0].cpu().numpy())
    Q_label = np.array(label[1].cpu().numpy())
    X_tsne=TSNE().fit_transform(feat)
    plt.figure(figsize=(5,5))

    X_s=X_tsne[:5]
    X_q=X_tsne[5:]
    colors = ['red', 'green', 'blue', 'purple', 'orange']

    # 为每个类的样本创建散点图
    # for class_value in range(len(y_train_final.unique())):
    for class_value in range(5):
        # 获取此类的示例的行索引
        row_ix = np.where( Q_label == class_value)
        # 创建这些样本的散布
        plt.scatter(X_q[row_ix, 0], X_q[row_ix, 1], label=class_value,c=colors[class_value],s=30)
        row_ix_s = np.where(S_label == class_value)
        plt.scatter(X_s[row_ix_s, 0], X_s[row_ix_s, 1], marker='v',c=colors[class_value],s=180,alpha=0.3)

    plt.legend(fontsize='large')
    # 绘制散点图\
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    plt.savefig(f'/home/luoshuicai/fewshot/vis/m40c/NA_HC/scatter/5shot_{timestamp}')
    return 0

def start_heatmap(similarity):
    print("正在进行热力图可视化...")
    similarityM = (-similarity).softmax(1).cpu().numpy().T
    # similarityM=cal_similarity_matrix(feat[:5],feat[5:])
    norm = Normalize(vmin=0, vmax=1)
    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(similarityM, cmap="viridis", aspect='auto', norm=norm)
    ax.set_xlabel('Query Samples')
    ax.set_ylabel('Classes')
    fig.colorbar(im, ax=ax)
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    plt.savefig(f'/home/luoshuicai/fewshot/vis/m40c/NA_HC/heatmap/heat_map5shot_{timestamp}')
    return 0

def cal_similarity_matrix(S, Q):
    """
    Calculate the cosine similarity matrix between support samples and query samples.

    Parameters:
    S (ndarray): Support matrix of shape (5, 128)
    Q (ndarray): Query matrix of shape (50, 128)

    Returns:
    ndarray: Similarity matrix of shape (5, 50)
    """
    # Normalize the support and query matrices
    S_norm = S / np.linalg.norm(S, axis=1, keepdims=True)  # Shape: (5, 128)
    Q_norm = Q / np.linalg.norm(Q, axis=1, keepdims=True)  # Shape: (50, 128)

    # Calculate cosine similarity
    similarity_matrix = np.dot(S_norm, Q_norm.T)  # Shape: (5, 50)

    return similarity_matrix

if __name__ == '__main__':
    sample_inpt = torch.randn((20, 256))
    q_label = torch.arange(5).repeat_interleave(3)
    s_label = torch.arange(5)
    net = hyperproto(k_way=5, n_shot=1, query=3)
    pred, loss = net(sample_inpt, [s_label, q_label])
