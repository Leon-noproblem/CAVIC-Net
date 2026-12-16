"""Training-only checkpoint boundaries for the two decoders and auxiliary heads."""
from contextlib import contextmanager, nullcontext

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@contextmanager
def private_bn_buffers(norms):
    # Recomputed training-mode BN uses minibatch statistics and updates private
    # copies. Restoring the original objects preserves their single real update.
    originals = []
    try:
        for bn in norms:
            for name in ("running_mean", "running_var", "num_batches_tracked"):
                original = getattr(bn, name)
                if original is not None:
                    originals.append((bn, name, original))
                    setattr(bn, name, original.clone())
        yield
    finally:
        for bn, name, original in originals:
            setattr(bn, name, original)


def run_block(fn, modules, *tensors):
    norms = [m for root in modules for m in root.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    return checkpoint(fn, *tensors, use_reentrant=False, preserve_rng_state=True,
                      context_fn=lambda: (nullcontext(), private_bn_buffers(norms)))


def decode(decoder, features, output_size):
    # Place the native-grid interpolation INSIDE the final checkpoint, so only
    # its stride-four input has to survive until recomputation.
    f1, f2, f3, f4 = features
    def neck(x1, x2, x3, x4):
        return decoder.up1(decoder.up2(decoder.up3(decoder.bridge(x4), x3), x2), x1)
    low = run_block(neck, (decoder.bridge, decoder.up3, decoder.up2, decoder.up1), f1, f2, f3, f4)
    def native(x):
        return decoder.final(F.interpolate(x, size=output_size, mode="bilinear", align_corners=False))
    return run_block(native, (decoder.final,), low)


def training_forward(model, image, vessel_prior):
    """Checkpoint the decoder and recurrent heads with their feature concatenations."""
    features = model.encoder(image)
    prior_features = run_block(model.prior_encoder, (model.prior_encoder,), vessel_prior)
    fused = [run_block(fusion, (fusion,), f, p) for fusion, f, p in zip(model.fusions, features, prior_features)]
    prior = vessel_prior.float()
    av = decode(model.av_decoder, fused, image.shape[-2:])
    od = decode(model.od_decoder, features, image.shape[-2:])
    a = model.artery_head(av)
    v = model.vein_head(av)
    od_logit = model.od_head(od)

    def skeleton(av_map, prior_map):
        return model.skeleton_head(torch.cat((av_map, prior_map), dim=1))
    sk_logit = run_block(skeleton, (model.skeleton_head,), av, prior)
    sk = torch.sigmoid(sk_logit)

    def crossing(av_map, prior_map, artery, vein, sk_map):
        return model.crossing_head(torch.cat((av_map, prior_map, torch.sigmoid(artery), torch.sigmoid(vein),
                                             sk_map), dim=1))
    cross_logit = run_block(crossing, (model.crossing_head,), av, prior, a, v, sk)
    cross = torch.sigmoid(cross_logit)

    def refinement(av_map, prior_map, artery, vein, sk_map, cross_map):
        ap, vp = torch.sigmoid(artery), torch.sigmoid(vein)
        topo = model.topology_fusion(torch.cat((av_map, prior_map, ap, vp, sk_map, cross_map), dim=1))
        delta = model.refiner(torch.cat((topo, ap, vp), dim=1))
        return artery + delta[:, 0:1], vein + delta[:, 1:2]
    steps = []
    for _ in range(model.refinement_iterations):
        a, v = run_block(refinement, (model.topology_fusion, model.refiner), av, prior, a, v, sk, cross)
        steps.append({"artery": a, "vein": v})
    return {"artery": a, "vein": v, "optic_disc": od_logit, "skeleton": sk_logit, "crossing": cross_logit,
            "refinement_logits": steps}



def checkpoint_swin(swin):
    """Recompute individual transformer blocks without changing their DropPath masks."""
    swin.gradient_checkpointing_disable()
    for stage in swin.encoder.layers:
        for block in stage.blocks:
            forward = block.forward

            def run(*args, _forward=forward, **kwargs):
                if torch.is_grad_enabled():
                    return checkpoint(_forward, *args, use_reentrant=False, **kwargs)
                return _forward(*args, **kwargs)

            block.forward = run
