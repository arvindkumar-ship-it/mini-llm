"""
Step 5 - The full pretraining loop on "The Verdict".

CPU: ~5-15 minutes for 10 epochs. GPU: well under a minute.
Saves the trained model to models/mini_gpt_verdict.pth (used by step 6).

Run:  python steps/05_pretraining/pretrain.py            (10 epochs)
      python steps/05_pretraining/pretrain.py --epochs 3          (experiment A)
      python steps/05_pretraining/pretrain.py --lr 0.004          (experiment B)
"""
import argparse
import sys
import time
from pathlib import Path

import tiktoken
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from llm.data import create_dataloader_v1
from llm.model import GPTModel
from llm.paths import MODELS_DIR, OUTPUTS_DIR, read_verdict
from llm.training import calc_loss_batch, evaluate_model, generate_and_print_sample, plot_losses

GPT_CONFIG_124M = {"vocab_size": 50257, "context_length": 256, "emb_dim": 768,
                   "n_heads": 12, "n_layers": 12, "drop_rate": 0.1, "qkv_bias": False}


def train_model_simple(model, train_loader, val_loader, optimizer, device, num_epochs,
                       eval_freq, eval_iter, start_context, tokenizer):
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1

    for epoch in range(num_epochs):                       # 1. loop over epochs
        model.train()                                     #    (dropout ON)
        for input_batch, target_batch in train_loader:    # 2. loop over batches
            optimizer.zero_grad()                         # 3. reset gradients from last step
            loss = calc_loss_batch(input_batch, target_batch, model, device)   # 4. forward + loss
            loss.backward()                               # 5. backprop: compute gradients
            optimizer.step()                              # 6. update weights
            tokens_seen += input_batch.numel()
            global_step += 1

            if global_step % eval_freq == 0:              # 7. periodic evaluation
                train_loss, val_loss = evaluate_model(model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"Ep {epoch + 1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

        generate_and_print_sample(model, tokenizer, device, start_context)   # 8. sample text each epoch

    return train_losses, val_losses, track_tokens_seen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.0004)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    text_data = read_verdict()
    split_idx = int(0.90 * len(text_data))

    torch.manual_seed(123)
    ctx = GPT_CONFIG_124M["context_length"]
    train_loader = create_dataloader_v1(text_data[:split_idx], batch_size=2, max_length=ctx, stride=ctx,
                                        drop_last=True, shuffle=True)
    val_loader = create_dataloader_v1(text_data[split_idx:], batch_size=2, max_length=ctx, stride=ctx,
                                      drop_last=False, shuffle=False)

    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")   # ~162M with ctx 256

    # AdamW: Adam with decoupled weight decay (regularisation)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    tokenizer = tiktoken.get_encoding("gpt2")

    start = time.time()
    train_losses, val_losses, tokens_seen = train_model_simple(
        model, train_loader, val_loader, optimizer, device,
        num_epochs=args.epochs, eval_freq=5, eval_iter=5,
        start_context="Every effort moves you", tokenizer=tokenizer)
    print(f"Training completed in {(time.time() - start) / 60:.2f} minutes.")

    OUTPUTS_DIR.mkdir(exist_ok=True)
    epochs_tensor = torch.linspace(0, args.epochs, len(train_losses))
    plot_losses(epochs_tensor, tokens_seen, train_losses, val_losses, save_path=OUTPUTS_DIR / "loss.png")

    MODELS_DIR.mkdir(exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict()},
               MODELS_DIR / "mini_gpt_verdict.pth")
    print("Saved ->", MODELS_DIR / "mini_gpt_verdict.pth")


if __name__ == "__main__":
    main()
