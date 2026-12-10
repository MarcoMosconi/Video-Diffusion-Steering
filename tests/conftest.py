import pytest
import torch


def _tiny_pipe(num_layers: int = 3):
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline, WanTransformer3DModel

    torch.manual_seed(0)
    transformer = WanTransformer3DModel(
        patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=12, in_channels=16, out_channels=16,
        text_dim=32, freq_dim=256, ffn_dim=32, num_layers=num_layers, cross_attn_norm=True,
        qk_norm="rms_norm_across_heads", rope_max_seq_len=32,
    )
    vae = AutoencoderKLWan(base_dim=3, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1,
                           temperal_downsample=[False, True, True])
    # same scheduler config as the real Wan2.1-1.3B repo
    scheduler = UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=3.0,
                                        num_train_timesteps=1000, solver_order=2, final_sigmas_type="zero")
    pipe = WanPipeline(tokenizer=None, text_encoder=None, transformer=transformer, vae=vae, scheduler=scheduler)
    pipe.set_progress_bar_config(disable=True)
    return pipe


@pytest.fixture(scope="session")
def tiny_pipe():
    return _tiny_pipe()


@pytest.fixture
def tier():
    # 9 frames -> 3 latent frames; 32x48 px -> latent 4x6 -> token grid 2x3
    return {"height": 32, "width": 48, "num_frames": 9, "steps": 3, "guidance_scale": 5.0}


@pytest.fixture
def embeds():
    g = torch.Generator().manual_seed(1)
    cond = torch.zeros(1, 16, 32)
    cond[:, :5] = torch.randn(1, 5, 32, generator=g)
    uncond = torch.zeros(1, 16, 32)
    uncond[:, :2] = torch.randn(1, 2, 32, generator=g)
    return cond, uncond
