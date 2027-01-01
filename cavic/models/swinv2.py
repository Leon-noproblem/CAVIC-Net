"""SwinV2-Large with the four CAVIC feature projections."""

from torch import nn

CAVIC_CHANNELS = (96, 192, 384, 768)


class SwinV2Encoder(nn.Module):
    def __init__(self, weights=None):
        super().__init__()
        from transformers import Swinv2Config, Swinv2Model

        # Use the author's natural-resolution model settings and Microsoft
        # backbone config. None of these settings requires a network download.
        config = Swinv2Config(
            image_size=1444,
            patch_size=4,
            embed_dim=192,
            depths=[2, 2, 18, 2],
            num_heads=[6, 12, 24, 48],
            window_size=12,
            drop_path_rate=0.1,
            mlp_ratio=4.0,
            pretrained_window_sizes=[0, 0, 0, 0],
        )
        self.swinv2 = Swinv2Model(config, add_pooling_layer=False)
        self.swinv2.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if weights is not None:
            from safetensors import safe_open

            with safe_open(str(weights), framework="pt") as handle:
                backbone = {
                    key.removeprefix("swinv2."): handle.get_tensor(key)
                    for key in handle.keys()
                    if key.startswith("swinv2.")
                }
            self.swinv2.load_state_dict(backbone, strict=True)
        self.projections = nn.ModuleList(nn.Conv2d(2 * c, c, 1) for c in CAVIC_CHANNELS)

    def forward(self, image):
        tokens, size = self.swinv2.embeddings(image)
        output = self.swinv2.encoder(
            tokens,
            size,
            output_hidden_states=True,
            output_hidden_states_before_downsampling=True,
            return_dict=True,
        )
        features = list(output.reshaped_hidden_states[1:])
        # Match the released segmentation model's final normalized features.
        features[-1] = (
            self.swinv2.layernorm(output.last_hidden_state).transpose(1, 2).reshape_as(features[-1])
        )
        return [project(feature) for project, feature in zip(self.projections, features)]
