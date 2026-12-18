"""Geo-ER (Balsebre, Yao, Cong, Hai, WWW 2022), ported from the official
implementation (github.com/PasqualeTurin/Geo-ER, model.py) onto GRACE's
own 4-relation classification setup instead of Geo-ER's original binary
match/no-match task -- the same adaptation used in prior work
doing for its Table 5 ("We extend it to predict multiple relations, by
modifying the last fully-connected layer"): only the final linear layer's
output width changes (2 -> 4) and the loss becomes NLLLoss over 4 classes
instead of 2; the distance embedding, neighborhood-attention mechanism, and
BERT text encoder are otherwise unchanged from the original architecture.

Text featurization is swapped from the original repo's fragile
"col name val X col latitude val Y ..." string-parsing convention (built for
their own OSM/Yelp export format) to GRACE's functions.textualize(),
since we already have that pipeline; the model architecture itself is not
touched by this swap.

Performance note: the official implementation embeds each neighbor name with
one un-batched BERT call per name, in a Python for-loop -- correct but far
too slow to train 4 cities' worth of data in a reasonable time (~30min/epoch
extrapolated to Singapore's size). This version batches every neighbor-name
BERT call in a minibatch into a single padded forward pass instead, which is
mathematically identical (frozen, no-grad, mean-pooled per name either way)
and roughly an order of magnitude faster.
"""
from transformers import BertModel
import torch
from torch import nn
import torch.nn.functional as F

C_EMB = 256
N_EMB = 256
A_EMB = 256


class GeoER(nn.Module):
    def __init__(self, device='cpu', finetuning=True, n_relationships=4,
                 c_emb=C_EMB, n_emb=N_EMB, a_emb=A_EMB, dropout=0.2):
        super().__init__()
        hidden_size = 768

        self.language_model = BertModel.from_pretrained('bert-base-uncased')
        self.neighbert = BertModel.from_pretrained('bert-base-uncased')

        self.device = device
        self.finetuning = finetuning

        self.drop = nn.Dropout(dropout)
        self.linear1 = nn.Linear(hidden_size + 2 * c_emb + n_emb, (hidden_size + 2 * c_emb + n_emb) // 2)
        self.linear2 = nn.Linear((hidden_size + 2 * c_emb + n_emb) // 2, n_relationships)

        self.neigh_linear = nn.Linear(2 * a_emb, n_emb)
        self.coord_linear = nn.Linear(1, 2 * c_emb)

        self.attn = nn.Linear(2 * a_emb, 1)
        self.w_attn = nn.Linear(hidden_size, a_emb)
        self.b_attn = nn.Linear(1, 1)

        self.relu = nn.ReLU()
        self.gelu = nn.GELU()
        self.leaky = nn.LeakyReLU()

    def _batch_embed_names(self, names, tokenizer):
        """Mean-pooled, frozen BERT embedding for a flat list of name strings,
        all encoded together in one padded forward pass."""
        enc = tokenizer(names, padding=True, truncation=True, max_length=32, return_tensors='pt')
        ids = enc['input_ids'].to(self.device)
        mask = enc['attention_mask'].to(self.device)
        with torch.no_grad():
            out = self.neighbert(ids, attention_mask=mask)[0]
            mask_f = mask.unsqueeze(-1).float()
            summed = (out * mask_f).sum(dim=1)
            counts = mask_f.sum(dim=1).clamp(min=1)
            pooled = summed / counts
        return pooled  # (len(names), 768)

    def forward(self, x, att_mask, x_dist, neigh_batch, tokenizer, training=True):
        x = x.to(self.device)
        att_mask = att_mask.to(self.device)
        x_dist = x_dist.to(self.device).float().view(-1, 1)
        b_s = x.shape[0]

        self.neighbert.eval()
        if training and self.finetuning:
            self.language_model.train()
            output = self.language_model(x, attention_mask=att_mask)
        else:
            self.language_model.eval()
            with torch.no_grad():
                output = self.language_model(x, attention_mask=att_mask)
        pooled_output = output[0][:, 0, :]

        # --- batch every name in this minibatch (nodes + all neighbors) into
        # a single frozen-BERT call, then slice per-example ---
        flat_names = []
        spans = []  # (node1_idx, node2_idx, neigh1_start, neigh1_end, neigh2_start, neigh2_end)
        for entry in neigh_batch:
            i0 = len(flat_names)
            flat_names.append(entry['name1'] or '')
            i1 = len(flat_names)
            flat_names.append(entry['name2'] or '')
            n1 = entry['neigh1'] or ['']
            n1s = len(flat_names)
            flat_names.extend(n1)
            n1e = len(flat_names)
            n2 = entry['neigh2'] or ['']
            n2s = len(flat_names)
            flat_names.extend(n2)
            n2e = len(flat_names)
            spans.append((i0, i1, n1s, n1e, n2s, n2e))

        all_embs = self._batch_embed_names(flat_names, tokenizer)

        neigh_reprs = []
        for b, entry in enumerate(neigh_batch):
            i0, i1, n1s, n1e, n2s, n2e = spans[b]
            x_node1 = all_embs[i0]
            x_node2 = all_embs[i1]
            x_neigh1 = all_embs[n1s:n1e]
            x_neigh2 = all_embs[n2s:n2e]

            dist1 = torch.tensor(entry['dist1'] or [1000.0], dtype=torch.float).view(-1, 1).to(self.device)
            dist2 = torch.tensor(entry['dist2'] or [1000.0], dtype=torch.float).view(-1, 1).to(self.device)

            concat1 = torch.cat([self.w_attn(x_node1).view(1, -1).repeat(x_neigh1.shape[0], 1), self.w_attn(x_neigh1)], 1)
            concat2 = torch.cat([self.w_attn(x_node2).view(1, -1).repeat(x_neigh2.shape[0], 1), self.w_attn(x_neigh2)], 1)

            att1 = F.softmax(self.leaky(self.attn(concat1)) + self.b_attn(dist1), dim=0)
            att2 = F.softmax(self.leaky(self.attn(concat2)) + self.b_attn(dist2), dim=0)

            ctx1 = torch.sum(self.w_attn(x_neigh1) * att1, dim=0)
            ctx2 = torch.sum(self.w_attn(x_neigh2) * att2, dim=0)

            sim1 = ctx1 * self.w_attn(x_node1)
            sim2 = ctx2 * self.w_attn(x_node2)
            neigh_reprs.append(self.relu(torch.cat([sim1, sim2])))

        neigh_reprs = torch.stack(neigh_reprs)
        neigh_reprs = self.neigh_linear(neigh_reprs)

        coord = self.coord_linear(x_dist)

        combined = torch.cat([pooled_output, coord, neigh_reprs], dim=1)
        combined = self.linear2(self.drop(self.gelu(self.linear1(combined))))
        return F.log_softmax(combined, dim=1)
