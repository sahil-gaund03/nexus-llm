"""Fast local CPU smoke test: train -> checkpoint -> resume -> eval -> generate."""

import tempfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from nexus.config import TrainingConfig, load_model_config
from nexus.evaluation.generate import generate_tokens
from nexus.model.transformer import NexusTransformer
from nexus.training.checkpoint import load_checkpoint
from nexus.training.train import train_model


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    model_cfg = load_model_config(repo_root / "configs" / "model_nexus_5m.yaml")
    # Use small context/batch locally so CPU smoke test finishes in seconds.
    smoke_model_cfg = type(model_cfg)(
        **{
            **model_cfg.__dict__,
            "context_length": 32,
        }
    )

    torch.manual_seed(42)
    num_samples = 24
    tokens = torch.randint(0, smoke_model_cfg.vocab_size, (num_samples, 33), dtype=torch.long)
    train_ds = TensorDataset(tokens[:16, :-1], tokens[:16, 1:])
    val_ds = TensorDataset(tokens[16:, :-1], tokens[16:, 1:])
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False)

    base_train_kw = {
        "run_name": "cpu-smoke",
        "status": "smoke_test",
        "seed": 42,
        "device": "cpu",
        "precision": "fp32",
        "batch_size": 4,
        "gradient_accumulation_steps": 1,
        "learning_rate": 3e-4,
        "min_learning_rate": 3e-5,
        "weight_decay": 0.1,
        "warmup_steps": 1,
        "grad_clip": 1.0,
        "log_interval": 1,
        "eval_interval": 2,
        "checkpoint_interval": 2,
        "checkpoint_retention": 2,
    }

    with tempfile.TemporaryDirectory(dir=repo_root / ".pytest_cache") as tmp:
        out_dir = Path(tmp) / "smoke_run"
        # Phase 1: train 2 steps and save checkpoint
        summary_1 = train_model(
            model_config=smoke_model_cfg,
            training_config=TrainingConfig(**base_train_kw, max_steps=2),
            train_loader=train_loader,
            val_loader=val_loader,
            output_dir=out_dir,
        )
        # Phase 2: resume from latest.pt up to 4 steps
        summary_2 = train_model(
            model_config=smoke_model_cfg,
            training_config=TrainingConfig(**base_train_kw, max_steps=4),
            train_loader=train_loader,
            val_loader=val_loader,
            output_dir=out_dir,
            resume_from=out_dir / "checkpoints" / "latest.pt",
        )

        # Reload best/latest checkpoint and generate greedy tokens
        model = NexusTransformer(smoke_model_cfg)
        load_checkpoint(out_dir / "checkpoints" / "latest.pt", model=model, restore_rng=False)
        gen_ids = generate_tokens(
            model, prompt_ids=[2, 15, 42], max_new_tokens=8, temperature=0.0, eos_token_id=3
        )

    print(
        f"CPU smoke test OK | params={summary_2['parameter_count']:,} | "
        f"step1={summary_1['global_step']} -> step2={summary_2['global_step']} | "
        f"last_loss={summary_2['last_train_loss']:.4f} | gen_len={len(gen_ids)}"
    )


if __name__ == "__main__":
    main()
