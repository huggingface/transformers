import torch

torch.set_num_threads(16)
inv_freq = 1.0 / (1_000_000.0 ** (torch.arange(0, 256, 2).float() / 256))
emb = torch.arange(820)[None, :, None].float() * inv_freq
emb = torch.cat((emb, emb), dim=-1)  # shape (1, 820, 256), values in [0, 819]

cos_mt = emb.cos()  # 16 threads
torch.set_num_threads(1)
cos_st = emb.cos()  # 1 thread (reference)

n_diff = int((cos_mt != cos_st).sum())
err_mt = (cos_mt.double() - emb.double().cos()).abs().max().item()
err_st = (cos_st.double() - emb.double().cos()).abs().max().item()
print(f"elements_differing_from_1thread={n_diff} max_abs_err_vs_fp64: 16threads={err_mt:.2g} 1thread={err_st:.2g}")
