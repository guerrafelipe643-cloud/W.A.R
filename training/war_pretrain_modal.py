import modal
import os

# 1. Imagem e Volume
imagem_war = modal.Image.debian_slim().pip_install(
    "torch", "transformers", "datasets", "matplotlib", "bitsandbytes"
)
app = modal.App("war-training-a100")
volume_pesos = modal.Volume.from_name("war-pesos", create_if_missing=True)


# 2. O Treino na Nuvem
@app.function(
    image=imagem_war,
    gpu="a100-80gb",
    timeout=86400,
    volumes={"/data": volume_pesos},
)
def treinar_war():
    import math
    import torch
    import torch.nn as nn
    from torch.optim.lr_scheduler import LambdaLR
    import matplotlib.pyplot as plt
    from transformers import AutoTokenizer
    from datasets import load_dataset

    print("🚀 Treinando na A100...")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # ==========================================================
    # 1. DIRETÓRIOS NA NUVEM (VOLUME MONTADO EM /data)
    # ==========================================================
    SAVE_DIR = "/data"
    backup_path = f"{SAVE_DIR}/WAR_receptor_novo_backup.pt"
    final_model_path = f"{SAVE_DIR}/WAR_receptor_final.pt"
    plot_path = f"{SAVE_DIR}/loss_grafico.png"

    if os.path.exists(backup_path):
        print("👀 RADAR DA A100 NO /data:", os.listdir(SAVE_DIR))
    else:
        print("👀 RADAR DA A100 NO /data: nenhum backup encontrado ainda.")

    # ==========================================================
    # 2. TOKENIZADOR QWEN 2.5
    # ==========================================================
    print("\nCarregando Tokenizador...")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B", use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    vocab_size = len(tokenizer)
    eos_token_id = tokenizer.eos_token_id
    print(f"Tokenizador: {tokenizer.name_or_path} | Vocab: {vocab_size} | EOS: {eos_token_id}")

    # ==========================================================
    # 3. DATASET EM STREAMING (ON-THE-FLY)
    # ==========================================================
    CONTEXT_LENGTH = 2048
    PACK_LENGTH = CONTEXT_LENGTH + 1
    BATCH_SIZE = 8
    GRAD_ACCUM_STEPS = 8

    print("\nConectando ao dataset FineWeb em streaming...")
    train_dataset = (
        load_dataset("HuggingFaceFW/fineweb", name="CC-MAIN-2024-10", split="train", streaming=True)
        .skip(1000)
    )
    val_dataset = (
        load_dataset("HuggingFaceFW/fineweb", name="CC-MAIN-2024-10", split="train", streaming=True)
        .take(1000)
    )

    def gerador_de_batches_infinito(dataset_iterable, tok, batch_size, pack_length):
        iterator = iter(dataset_iterable)
        buffer = []
        batch = []
        while True:
            try:
                example = next(iterator)
            except StopIteration:
                iterator = iter(dataset_iterable)
                example = next(iterator)

            texto = example.get("text", "")
            if not texto or len(texto.strip()) < 100:
                continue

            ids = tok.encode(texto, add_special_tokens=False)
            ids.append(tok.eos_token_id)
            buffer.extend(ids)

            while len(buffer) >= pack_length:
                seq = buffer[:pack_length]
                buffer = buffer[pack_length:]
                batch.append(seq)
                if len(batch) == batch_size:
                    yield torch.tensor(batch, dtype=torch.long)
                    batch = []

    train_loader = gerador_de_batches_infinito(train_dataset, tokenizer, BATCH_SIZE, PACK_LENGTH)
    val_loader = gerador_de_batches_infinito(val_dataset, tokenizer, BATCH_SIZE, PACK_LENGTH)

    # ==========================================================
    # 4. CONFIGURAR DISPOSITIVO
    # ==========================================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = torch.cuda.is_bf16_supported() if device.type == "cuda" else False
    print(f"\nDispositivo: {device} | BF16 habilitado: {use_bf16}")

    # ==========================================================
    # 5. ARQUITETURA DO MODELO WAR (COM RoPE)
    # ==========================================================
    d_model = 1536
    context_length = CONTEXT_LENGTH
    n_heads = 12
    n_blocks = 20

    def rotate_half(x):
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    class RoPE(nn.Module):
        def __init__(self, dim, max_seq_len=8192, base=10000.0):
            super().__init__()
            inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
            t = torch.arange(max_seq_len, dtype=torch.float32)
            freqs = torch.outer(t, inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)
            self.register_buffer("cos", emb.cos()[None, None, :, :], persistent=False)
            self.register_buffer("sin", emb.sin()[None, None, :, :], persistent=False)

        def forward(self, q, k):
            seq_len = q.shape[2]
            cos = self.cos[:, :, :seq_len, :].to(q.dtype)
            sin = self.sin[:, :, :seq_len, :].to(q.dtype)
            q_out = (q * cos) + (rotate_half(q) * sin)
            k_out = (k * cos) + (rotate_half(k) * sin)
            return q_out, k_out

    class SwiGLUFFN(nn.Module):
        def __init__(self, d_model):
            super().__init__()
            hidden_dim = 4096
            self.w1 = nn.Linear(d_model, hidden_dim, bias=False)
            self.w2 = nn.Linear(hidden_dim, d_model, bias=False)
            self.w3 = nn.Linear(d_model, hidden_dim, bias=False)

        def forward(self, x):
            return self.w2(self.w1(x) * torch.nn.functional.silu(self.w3(x)))

    class RMSNorm(nn.Module):
        def __init__(self, d_model, eps=1e-6):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(d_model))

        def forward(self, x):
            norm_x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
            return norm_x * self.weight

    class MultiHeadAttention(nn.Module):
        def __init__(self, d_model, n_heads, context_length=8192):
            super().__init__()
            assert d_model % n_heads == 0, "d_model deve ser divisível por n_heads"
            self.n_heads = n_heads
            self.d_head = d_model // n_heads
            self.q_proj = nn.Linear(d_model, d_model)
            self.k_proj = nn.Linear(d_model, d_model)
            self.v_proj = nn.Linear(d_model, d_model)
            self.out_proj = nn.Linear(d_model, d_model)
            self.rope = RoPE(self.d_head, max_seq_len=context_length)

        def forward(self, x, is_causal=True):
            B, T, C = x.shape
            Q = self.q_proj(x).reshape(B, T, self.n_heads, self.d_head).transpose(1, 2)
            K = self.k_proj(x).reshape(B, T, self.n_heads, self.d_head).transpose(1, 2)
            V = self.v_proj(x).reshape(B, T, self.n_heads, self.d_head).transpose(1, 2)
            Q, K = self.rope(Q, K)
            out = torch.nn.functional.scaled_dot_product_attention(Q, K, V, is_causal=is_causal)
            out = out.transpose(1, 2).contiguous().reshape(B, T, C)
            return self.out_proj(out)

    class TransformerBlock(nn.Module):
        def __init__(self, d_model, n_heads, context_length):
            super().__init__()
            self.ln1 = RMSNorm(d_model)
            self.mha = MultiHeadAttention(d_model, n_heads, context_length)
            self.ln2 = RMSNorm(d_model)
            self.ffn = SwiGLUFFN(d_model)

        def forward(self, x, is_causal=True):
            x = x + self.mha(self.ln1(x), is_causal=is_causal)
            x = x + self.ffn(self.ln2(x))
            return x

    class GPT(nn.Module):
        def __init__(self, d_model, n_heads, n_blocks, vocab_size, context_length):
            super().__init__()
            self.token_emb = nn.Embedding(vocab_size, d_model)
            self.ln_f = RMSNorm(d_model)
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
            self.blocks = nn.ModuleList(
                [TransformerBlock(d_model, n_heads, context_length) for _ in range(n_blocks)]
            )
            self.init_weights(n_blocks)
            self.lm_head.weight = self.token_emb.weight

        def forward(self, tokens, targets=None):
            B, T = tokens.shape
            x = self.token_emb(tokens)
            for block in self.blocks:
                x = block(x)
            x = self.ln_f(x)
            if targets is None:
                return self.lm_head(x[:, [-1], :])
            logits = self.lm_head(x)
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.reshape(-1),
            )
            return loss

        def init_weights(self, n_blocks):
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                    if module.bias is not None:
                        torch.nn.init.zeros_(module.bias)
                elif isinstance(module, nn.Embedding):
                    torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            residual_std = 0.02 / math.sqrt(2 * n_blocks)
            for block in self.blocks:
                torch.nn.init.normal_(block.mha.out_proj.weight, mean=0.0, std=residual_std)
                torch.nn.init.normal_(block.ffn.w2.weight, mean=0.0, std=residual_std)

    print("Inicializando modelo com RoPE...")
    gpt = GPT(d_model, n_heads, n_blocks, vocab_size, context_length).to(device)

    # ==========================================================
    # 6. OTIMIZADOR, SCHEDULER E RESTAURAÇÃO DE CHECKPOINT
    # ==========================================================
    TOTAL_STEPS = 50_000
    FALLBACK_START_STEP = 3600

    optimizer = torch.optim.AdamW(
        gpt.parameters(),
        lr=1.5e-4,
        betas=(0.95, 0.99),
        weight_decay=0.1,
        fused=True,
    )

    def lr_lambda(step):
        step_val = max(0, int(step))
        warmup_steps = 2000
        if step_val < warmup_steps:
            progresso_warmup = float(step_val) / float(max(1, warmup_steps))
            return 0.5 + (0.5 * progresso_warmup)
        progress = float(step_val - warmup_steps) / float(max(1, TOTAL_STEPS - warmup_steps))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

    start_step = 10400
    optimizer_restaurado = False

    if os.path.exists(backup_path):
        print(f"Backup encontrado! Restaurando de: {backup_path}")
        ckpt = torch.load(backup_path, map_location=device, weights_only=True)

        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            estado_limpo = {
                k.replace("_orig_mod.", ""): v for k, v in ckpt["model_state_dict"].items()
            }
            gpt.load_state_dict(estado_limpo)
            if "optimizer_state_dict" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                optimizer_restaurado = True
            start_step = int(ckpt.get("step", FALLBACK_START_STEP))
            print(
                f"Modelo restaurado no step {start_step} "
                f"({'com estado do otimizador' if optimizer_restaurado else 'sem estado do otimizador'})."
            )
        else:
            estado_limpo = {k.replace("_orig_mod.", ""): v for k, v in ckpt.items()}
            gpt.load_state_dict(estado_limpo)
            start_step = FALLBACK_START_STEP
            print(f"Pesos antigos restaurados no step {start_step} (sem estado do otimizador).")
    else:
        print("Nenhum backup encontrado. Iniciando do zero.")
    for group in optimizer.param_groups:
        group.setdefault("initial_lr", group["lr"])
    scheduler = LambdaLR(
        optimizer,
        lr_lambda,
        last_epoch=(start_step - 1) if start_step > 0 else -1,
    )

    gpt = torch.compile(gpt)

    @torch.no_grad()
    def evaluate(model, val_loader_gen, num_batches, dev):
        model.eval()
        total_loss = 0.0
        for _ in range(num_batches):
            batch = next(val_loader_gen).to(dev)
            inputs, targets = batch[:, :-1], batch[:, 1:]
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss = model(inputs, targets=targets)
            total_loss += loss.item()
        model.train()
        return total_loss / max(1, num_batches)

    def salvar_checkpoint_completo(caminho, passo, val_perda=None):
        modelo_limpo = {
            k.replace("_orig_mod.", ""): v.cpu() for k, v in gpt.state_dict().items()
        }
        payload = {
            "step": passo,
            "model_state_dict": modelo_limpo,
            "optimizer_state_dict": optimizer.state_dict(),
        }
        if val_perda is not None:
            payload["val_loss"] = val_perda
        torch.save(payload, caminho)
        volume_pesos.commit()

    losses = []
    val_losses = []
    accum_loss = 0.0
    log_steps = 0
    ultimo_val_loss = None

    print(f"\n🚀 Iniciando Treinamento a partir do step {start_step + 1}/{TOTAL_STEPS:,}!")
    gpt.train()
    optimizer.zero_grad(set_to_none=True)

    for step in range(start_step + 1, TOTAL_STEPS + 1):
        for _ in range(GRAD_ACCUM_STEPS):
            batch = next(train_loader).to(device)
            inputs = batch[:, :-1]
            targets = batch[:, 1:]

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss = gpt(inputs, targets=targets)
                loss_scaled = loss / GRAD_ACCUM_STEPS

            loss_scaled.backward()
            accum_loss += loss.item()
            log_steps += 1

        torch.nn.utils.clip_grad_norm_(gpt.parameters(), max_norm=0.5)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()

        if step % 1 == 0:
            loss_media = accum_loss / max(1, log_steps)
            losses.append(loss_media)
            lr_atual = scheduler.get_last_lr()[0]
            print(f"Step {step:,}/{TOTAL_STEPS:,} | Loss Média: {loss_media:.4f} | LR: {lr_atual:.6f}")
            accum_loss = 0.0
            log_steps = 0

        if step % 200 == 0:
            val_loss = evaluate(gpt, val_loader, num_batches=10, dev=device)
            ultimo_val_loss = val_loss
            val_losses.append(val_loss)
            print(f"--> Validation Loss: {val_loss:.4f}")
            salvar_checkpoint_completo(backup_path, step, val_perda=val_loss)
            print(f"--> Backup completo salvo na nuvem (Step {step})!")

    # ==========================================================
    # 7. SALVAMENTO FINAL E GRÁFICO
    # ==========================================================
    print("\nTreinamento terminado! Salvando checkpoint final e modelo na nuvem...")
    ultimo_step = step if "step" in locals() else start_step
    salvar_checkpoint_completo(backup_path, ultimo_step, val_perda=ultimo_val_loss)

    modelo_final_limpo = {
        k.replace("_orig_mod.", ""): v.cpu() for k, v in gpt.state_dict().items()
    }
    torch.save(modelo_final_limpo, final_model_path)
    volume_pesos.commit()

    plt.figure(figsize=(10, 5))
    plt.plot(losses, label="Training Loss")
    if val_losses:
        val_x = [i * 200 for i in range(1, len(val_losses) + 1)]
        plt.plot(val_x, val_losses, color="r", marker="o", linestyle="--", label="Validation Loss")
    plt.xlabel("Steps")
    plt.ylabel("Loss")
    plt.title("WAR Training vs Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    volume_pesos.commit()

    print("✅ Pesos finais, backup e gráfico salvos no Volume da Modal!")


# ==========================================================
# 3. ENTRYPOINT LOCAL (ASSÍNCRONO VIA .spawn())
# ==========================================================
@app.local_entrypoint()
def main():
    print("🛸 Disparando o treino W.A.R. de forma assíncrona na A100...")
    call = treinar_war.spawn()
    print(f"✅ Função despachada! Function Call ID: {call.object_id}")
    print("O container segue rodando na nuvem mesmo se você fechar o terminal ou desligar o PC.")
    print("Para baixar os arquivos finais depois, rode o script de download ou use o CLI da Modal.")