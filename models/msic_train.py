"""
MSIC training -- best-effort reconstruction (authors' recipe is undocumented).

The repo's train.py is broken: it unpacks 5 losses (`loss1..loss5 = model(input)`)
but HealthConditionModel.forward returns 8 (model.py:447), and the loss weights
default to 0 with no documented values / run-script. This script does the minimal
CORRECT multi-task training instead: consume all 8 losses, weight 1.0 each, save a
checkpoint EVERY epoch (the repo only checkpoints after >=16 epochs), and skip wandb
+ the slow BioBART text-eval. The model architecture and losses are the repo's own
model.py (UNCHANGED) -> the synthetic records remain MSIC's, not ours.

8 losses (model.py:447): rc_loss_sym, rc_loss_diag, rc_loss_med, kld_loss,
loss_multi_diag, chief_loss(text), his_loss(text), med_loss(text).

Run in the `msic` env with cwd = the MSIC repo dir (so `from model import ...` and the
relative ./biobart-v2-base + ./data paths resolve):
  python msic_train.py --epoches 8 --cuda 0          # full
  python msic_train.py --epoches 1 --cap 200 --cuda 0  # smoke
-> checkpoints ./data/log_our_model/model_epoch{N}.pt
"""
import os, sys, argparse, time
os.environ.setdefault("WANDB_MODE", "disabled")
_HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(_HERE); sys.path.insert(0, _HERE)   # model.py uses relative ./biobart-v2-base + ./data
import numpy as np, torch, dill, transformers
from torch.optim import Adam
from tqdm import tqdm
from transformers import AutoTokenizer
from model import HealthConditionModel

torch.manual_seed(2023); np.random.seed(2023)
DATA = "./data/records_final_mimic3.pkl"
VOC = "./data/voc_final_mimic3.pkl"
LOG = "./data/log_our_model"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epoches", type=int, default=8)
    ap.add_argument("--cuda", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--end_lr", type=float, default=5e-7)
    ap.add_argument("--warmup_steps", type=int, default=6000)
    ap.add_argument("--w_rc", type=float, default=1.0)
    ap.add_argument("--w_rc_sym", type=float, default=-1.0, help="per-modality rc weight; <0 falls back to --w_rc")
    ap.add_argument("--w_rc_diag", type=float, default=-1.0)
    ap.add_argument("--w_rc_med", type=float, default=-1.0)
    ap.add_argument("--w_kld", type=float, default=1.0)
    ap.add_argument("--w_multi", type=float, default=1.0)
    ap.add_argument("--w_chief", type=float, default=1.0)
    ap.add_argument("--w_his", type=float, default=1.0)
    ap.add_argument("--w_med", type=float, default=1.0)
    ap.add_argument("--cap", type=int, default=0, help="cap #train patients (smoke)")
    ap.add_argument("--tag", default="", help="checkpoint name tag to avoid clobbering runs")
    ap.add_argument("--data_seed", type=int, default=-1, help="if>=0, shuffle patients before split (fresh held-out eval); train+run MUST use same seed")
    args = ap.parse_args()
    os.makedirs(LOG, exist_ok=True)
    t0 = time.time()
    rcs = args.w_rc_sym if args.w_rc_sym >= 0 else args.w_rc   # per-modality rc weights
    rcd = args.w_rc_diag if args.w_rc_diag >= 0 else args.w_rc
    rcm = args.w_rc_med if args.w_rc_med >= 0 else args.w_rc

    data = dill.load(open(DATA, "rb"))
    data = [i for i in data if len(i) <= 5]
    if args.data_seed >= 0:
        import random as _r; _r.Random(args.data_seed).shuffle(data)   # fresh train/test split for clean held-out eval
    voc = dill.load(open(VOC, "rb"))
    sym_voc, diag_voc, med_voc = voc["sym_voc"], voc["diag_voc"], voc["med_voc"]
    voc_size = (len(sym_voc.idx2word), len(diag_voc.idx2word), len(med_voc.idx2word))
    split = int(len(data) * 4 / 5)
    data_train = data[:split]
    if args.cap:
        data_train = data_train[:args.cap]

    device = torch.device(f"cuda:{args.cuda}")
    _ = AutoTokenizer.from_pretrained("biobart-v2-base")  # validates BioBART files; model loads its own
    model = HealthConditionModel(voc_size, emb_dim=256, device=device).to(device)

    no_decay = ['bias', 'layer_norm', 'LayerNorm']
    pg = [{'params': [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay) and p.requires_grad], 'weight_decay': 0.01},
          {'params': [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay) and p.requires_grad], 'weight_decay': 0.0}]
    opt = Adam(pg, lr=args.lr, eps=1e-8)
    total = args.epoches * len(data_train)
    sched = transformers.get_polynomial_decay_schedule_with_warmup(
        opt, num_warmup_steps=args.warmup_steps, num_training_steps=total, lr_end=args.end_lr)
    print(f"train patients={len(data_train)} | voc sym/diag/med={voc_size} | epoches={args.epoches}", flush=True)

    for epoch in range(args.epoches):
        model.train(); run = 0.0
        for input in tqdm(data_train, desc=f"ep{epoch+1}"):
            rc_sym, rc_diag, rc_med, kld, multi_diag, chief, his, med = model(input)
            loss = (rcs * rc_sym + rcd * rc_diag + rcm * rc_med + args.w_kld * kld
                    + args.w_multi * multi_diag + args.w_chief * chief
                    + args.w_his * his + args.w_med * med)
            loss.backward(); opt.step(); sched.step(); model.zero_grad()
            run += float(loss.item())
        ckpt = os.path.join(LOG, f"model_{args.tag}_epoch{epoch+1}.pt" if args.tag else f"model_epoch{epoch+1}.pt")
        torch.save(model.state_dict(), ckpt)
        print(f"[epoch {epoch+1}] mean_loss={run/max(1,len(data_train)):.4f} -> saved {ckpt} [{time.time()-t0:.0f}s]", flush=True)
    print(f"[done] {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
