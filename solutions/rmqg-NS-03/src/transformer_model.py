import torch
from torch import nn
from transformers import AutoModel


class SafetyTransformer(nn.Module):
    def __init__(self, model_name, num_labels=6, dropout=0.15):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, num_labels)
        self.highrisk = nn.Linear(hidden, 1)
        self.risk = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def resize_token_embeddings(self, size):
        self.encoder.resize_token_embeddings(size)

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        out = self.encoder(**kwargs)
        pooled = out.last_hidden_state[:, 0]
        pooled = self.dropout(pooled)
        return {
            "logits": self.classifier(pooled),
            "highrisk_logit": self.highrisk(pooled).squeeze(-1),
            "risk_logit": self.risk(pooled).squeeze(-1),
        }
