import math, torch, torch.nn.functional as F
torch.manual_seed(1)
torch.set_printoptions(precision=5, sci_mode=False)
B, S, H, dh, C = 1, 6, 1, 4, 3
q = torch.randn(B,S,H,dh); k = torch.randn(B,S,H,dh); v = torch.randn(B,S,H,dh)
q = F.elu(q)+1; k = F.elu(k)+1
log_lam = F.logsigmoid(torch.randn(B,S,H)*0.5 + 2.0)
# reference
M = torch.zeros(B,H,dh,dh); z = torch.zeros(B,H,dh); ys=[]
for t in range(S):
    lam = log_lam[:,t].exp()
    M = lam[:,:,None,None]*M + k[:,t][..., :, None]*v[:,t][..., None, :]
    z = lam[:,:,None]*z + k[:,t]
    num = torch.einsum("bhk,bhkv->bhv", q[:,t], M)/math.sqrt(dh)
    den = torch.einsum("bhk,bhk->bh", q[:,t], z)
    ys.append(num/den[...,None])
# chunk
NC = S//C
qc_ = q.view(B,NC,C,H,dh).permute(0,1,3,2,4); kc_ = k.view(B,NC,C,H,dh).permute(0,1,3,2,4); vc_ = v.view(B,NC,C,H,dh).permute(0,1,3,2,4)
G = log_lam.view(B,NC,C,H).permute(0,1,3,2).cumsum(-1)
mask = torch.triu(torch.ones(C,C,dtype=torch.bool), diagonal=1)
W = (G[...,:,None]-G[...,None,:]).masked_fill(mask, float("-inf")).exp()
att = (qc_ @ kc_.transpose(-1,-2))/math.sqrt(dh) * W
y_intra = att @ vc_; z_intra = W @ kc_
expG = G.exp()
y = torch.empty_like(y_intra); M2 = torch.zeros(B,H,dh,dh); z2 = torch.zeros(B,H,dh)
for c in range(NC):
    qc = qc_[:,c]*expG[:,c,:,:,None]
    y_inter = torch.einsum("bhck,bhkv->bhcv", qc, M2)
    den = (qc*z2[:,:,None,:]).sum(-1) + (qc_[:,c]*z_intra[:,c]).sum(-1)
    y[:,c] = (y_intra[:,c]+y_inter)/den.clamp_min(1e-6).unsqueeze(-1)
    Gc = G[:,c]
    g_last = Gc[:,:,-1].exp(); d = (Gc[:,:,-1:]-Gc).exp()
    kd = kc_[:,c]*d[...,None]
    M2 = M2*g_last[...,None,None] + torch.einsum("bhck,bhcv->bhkv", kd, vc_[:,c])
    z2 = z2*g_last[...,None] + kd.sum(2)
y_ref = torch.stack(ys, dim=1)
y_chunk = y.permute(0,1,3,2,4).reshape(B,S,H,dh)
print("ref  :", y_ref[0,:,:,0].flatten())
print("chunk:", y_chunk[0,:,:,0].flatten())
