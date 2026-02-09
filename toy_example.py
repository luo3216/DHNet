# samples = 5 * torch.randn(10000, 1, 512).cuda()
# s0 = support_[0]
# s1 = support_[1]
# s2 = support_[2]
# s3 = support_[3]
# s4 = support_[4]
# t1 = 0
# t2 = 0
# t3 = 0
# t4 = 0
# t5 = 0
# for i in range(len(samples)):
#     if torch.norm(samples[i] - support_[0]) <= 150 and t1 < 5:  # (6,512)
#         s0 = torch.cat((s0, samples[i]), 0)
#         t1 = t1 + 1
#     if torch.norm(samples[i] - support_[1]) <= 150 and t2 < 5:
#         s1 = torch.cat((s1, samples[i]), 0)
#         t2 = t2 + 1
#     if torch.norm(samples[i] - support_[2]) <= 150 and t3 < 5:
#         s2 = torch.cat((s2, samples[i]), 0)
#         t3 = t3 + 1
#     if torch.norm(samples[i] - support_[3]) <= 150 and t4 < 5:
#         s3 = torch.cat((s3, samples[i]), 0)
#         t4 = t4 + 1
#     if torch.norm(samples[i] - support_[4]) <= 150 and t5 < 5:
#         s4 = torch.cat((s4, samples[i]), 0)
#         t5 = t5 + 1
#     if t1 + t2 + t3 + t4 + t5 == 20:
#         break
#
# support_expand = torch.cat((s0, s1, s2, s3, s4), 0)

"""
s0 = support_[0]
s0 = torch.cat((s0, w1_), 0) # (5,512)
s1 = support_[1]
s1 = torch.cat((s1, w2_), 0)
s2 = support_[2]
s2 = torch.cat((s2, w3_), 0)
s3 = support_[3]
s3 = torch.cat((s3, w4_), 0)
s4 = support_[4]
s4 = torch.cat((s4, w5_), 0)

l1 = torch.norm(w1_-s0[0])
l2 = torch.norm(w2_-s1[0])
l3 = torch.norm(w3_-s2[0])
l4 = torch.norm(w4_-s3[0])
l5 = torch.norm(w5_-s4[0])
loss_distance = l1+l2+l3+l4+l5  # 588

w1_n = F.normalize(w1_, p=2, dim=1, eps=1e-12).reshape(4,1,-1)
w2_n = F.normalize(w2_, p=2, dim=1, eps=1e-12).reshape(4,1,-1)
w3_n = F.normalize(w3_, p=2, dim=1, eps=1e-12).reshape(4,1,-1)
w4_n = F.normalize(w4_, p=2, dim=1, eps=1e-12).reshape(4,1,-1)
w5_n = F.normalize(w5_, p=2, dim=1, eps=1e-12).reshape(4,1,-1)

loss_cosine1 = 0
loss_cosine2 = 0
loss_cosine3 = 0
loss_cosine4 = 0
loss_cosine5 = 0
support_n = F.normalize(support, p=2, dim=1, eps=1e-12).reshape(5,1,-1)
for i in range(len(w1_)):
    loss_cosine1 = torch.abs(torch.matmul(w1_n[i],support_n[0].transpose(0,1)))+loss_cosine1
    loss_cosine2 = torch.abs(torch.matmul(w2_n[i], support_n[1].transpose(0,1))) + loss_cosine2
    loss_cosine3 = torch.abs(torch.matmul(w3_n[i], support_n[2].transpose(0,1))) + loss_cosine3
    loss_cosine4 = torch.abs(torch.matmul(w4_n[i], support_n[3].transpose(0,1))) + loss_cosine4
    loss_cosine5 = torch.abs(torch.matmul(w5_n[i], support_n[4].transpose(0,1))) + loss_cosine5

loss_cosine = loss_cosine1+loss_cosine2+loss_cosine3+loss_cosine4+loss_cosine5  # 0.4008

support_ = torch.cat((s0, s1, s2, s3, s4), 0).reshape(5,5,-1)  # (5,5,512)
proto_ = support_.mean(1) # 5*512
"""

# w1_ = torch.sigmoid(self.w1_linear(self.w1))  # (4,512)
# self.mask = torch.randn(5, 512).cuda()
