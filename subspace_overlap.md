# IC013 Block 1: Experiment −1 (subspace overlap)

Scripts, under `scripts/`:

- `backbones.py` adds `ibot_base` and `dinov3_base` to SOAP's registry.
- `make_imagenet_list.py` builds a 15-images-per-class list, seed 0.
- `run_fit.py` imports SOAP's own `fit_WCE` and `fit_projector` unchanged, plus 5 N(0,1) noise-image features and an optional fp16 cache.
- `subspace_overlap.py` computes the CPU metrics.
- `run_gpu.sh` is the end-to-end GPU driver.
- `smoke_patch.py` holds CPU copies of SOAP scripts for the day-0 smoke test.

SOAP is pinned at `dsb-ifi/soap@06ede71`. No datasets or features are committed (non-commercial licences).

## Metrics

- k = |{d: w_d > 0.5}|, using SOAP defaults from `main_salient.py` (scaled, gamma=1, mu=2, tau=0.05).
- Index overlap |S ∩ topk| / k.
- Weighted overlap trace(V diag(w) V^T · P_topk) / k = sum_{d in topk} w_d / k.
- Principal angles of span(V_S) vs top-k and vs INSID3 (uncentred SVD of patch features of one / five N(0,1) input tensors, top-k right-singular vectors): mean cos² and largest angle.
- Null k/D, plus a 200-draw Monte-Carlo null (mean cos², median largest angle).

## Project lead rulings (2026-10-25)

1. The headline row uses SOAP as released: `main_salient` defaults mu=2, tau=0.05, S={w>0.5}. mu/tau are not tuned. Any sensitivity row is labelled and kept out of the stop rule.
2. Weighted overlap = sum_{d in topk} w_d / k, which equals trace(P_SOAP P_topk)/k in the shared eigenbasis.
3. Sample: 15 images/class, seed 0.
4. INSID3 primary: 1 N(0,1) image, uncentred SVD. A 5-noise variant is also reported. An optional INSID3-pool row (black/white/gradient) is labelled and kept out of the stop rule.
5. DINOv2 main row = `vit_base_patch14_reg4_dinov2` (registers, as SOAP used). An optional non-register row is labelled separately.
6. Loader sources: iBOT = official iBOT ViT-B/16 teacher checkpoint; DINOv3 = timm `vit_base_patch16_dinov3.lvd1689m`.
