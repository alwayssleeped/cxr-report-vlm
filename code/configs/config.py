"""
Training configuration for Experiment 1: Frozen Ark⁺ + Frozen Qwen Alignment.
"""
import os


class Config:
    # ============================================================
    # Paths
    # ============================================================
    # Ark⁺ pretrained checkpoint (Swin-Large-768)
    ark_ckpt_path = os.path.expanduser(os.environ.get("ARK_CHECKPOINT", "weights/ark.pth.tar"))

    # Qwen2.5-7B-Instruct (local path or HuggingFace model id)
    qwen_path = os.environ.get("QWEN_MODEL_PATH", "Qwen/Qwen2.5-7B-Instruct")

    # MIMIC-CXR cleaned CSVs
    train_csv = os.path.expanduser(os.environ.get("CXR_TRAIN_CSV", "data/train.csv"))
    val_csv = os.path.expanduser(os.environ.get("CXR_VAL_CSV", "data/val.csv"))
    test_csv = os.path.expanduser(os.environ.get("CXR_TEST_CSV", "data/test.csv"))

    # Output directory for checkpoints and logs
    output_dir = os.path.expanduser(os.environ.get("CXR_OUTPUT_DIR", "runs"))

    # ============================================================
    # Model
    # ============================================================
    num_visual_tokens = 64          # M: number of visual tokens fed into Qwen
    adapter_input_dim = 768         # 48x48 Ark feature channels
    adapter_hidden_dim = 3072       # RegionAdapter hidden dim (4x input)
    qwen_hidden_dim = 3584          # Qwen2.5-7B hidden size
    ark_return_stage = 3            # ArkWrapper selects the 768-dim 48x48 feature map
    perceiver_layers = 2            # cross-attention resampler depth
    perceiver_heads = 8             # cross-attention heads

    # ============================================================
    # Image preprocessing
    # ============================================================
    image_size = 768

    # ============================================================
    # Tokenizer
    # ============================================================
    max_length = 256                # max tokenized text length (MIMIC reports ~120 avg)

    # ============================================================
    # Training
    # ============================================================
    batch_size = 9                  # micro-batch per GPU; fits 48GB RTX 8000
    gradient_accumulation_steps = 2 # effective batch = 9 * 2 GPUs * 2 = 36
    learning_rate = 1e-4
    weight_decay = 0.01
    num_epochs = 3                  # 3 epochs for 100K subset
    max_grad_norm = 1.0             # gradient clipping

    # ============================================================
    # Mixed precision
    # ============================================================
    use_bf16 = True

    # ============================================================
    # Data loading
    # ============================================================
    num_workers = 6                 # per process; 12 workers total with 2 GPUs
    prefetch_factor = 3

    # ============================================================
    # Clinical class-balanced sampling
    # ============================================================
    use_clinical_sampling = True
    target_no_finding_fraction = 0.25
    sampling_uncertain_weight = 0.5
    sampling_rarity_power = 0.5
    sampling_max_rarity_boost = 4.0
    sampling_seed = 42

    # ============================================================
    # Clinical auxiliary supervision
    # ============================================================
    clinical_loss_weight = 0.15
    clinical_loss_warmup_steps = 500
    clinical_pos_weight_max = 5.0
    clinical_uncertain_target = 0.5
    clinical_uncertain_weight = 0.5
    clinical_token_weight = 3.0
    clinical_uncertain_token_weight = 2.0
    use_spatial_position_encoding = True

    # Optional disease-guided decoding after the clinical head is trained.
    clinical_guidance = False
    clinical_guidance_threshold = 0.5

    # ============================================================
    # Logging & checkpointing
    # ============================================================
    log_interval = 5                # print loss every N optimizer steps
    eval_interval = 500             # run validation every N steps
    save_interval = 1000            # save checkpoint every N steps
    save_top_k = 3                  # keep top-K checkpoints by val loss

    # ============================================================
    # Debug (set to small number for smoke test)
    # ============================================================
    max_train_samples = None        # e.g. 200 for quick test
    max_val_samples   = None        # e.g. 50  for quick test

    # ============================================================
    # Generation (evaluation)
    # ============================================================
    max_new_tokens = 512
    do_sample = False               # greedy decoding for reproducibility


# Singleton
config = Config()
