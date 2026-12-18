import os
from logging import getLogger

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from recbole.model.abstract_recommender import SequentialRecommender
from recbole.model.loss import BPRLoss


class MixerBlock(nn.Module):
    """MLP-Mixer block for [batch, sequence, hidden] tensors."""

    def __init__(self, sequence_length, hidden_size, token_mlp_size,
                 channel_mlp_size, dropout, layer_norm_eps):
        super().__init__()
        self.token_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.token_mlp = nn.Sequential(
            nn.Linear(sequence_length, token_mlp_size), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(token_mlp_size, sequence_length),
            nn.Dropout(dropout),
        )
        self.channel_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.channel_mlp = nn.Sequential(
            nn.Linear(hidden_size, channel_mlp_size), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(channel_mlp_size, hidden_size),
            nn.Dropout(dropout),
        )

    def forward(self, hidden_states, padding_mask):
        token_input = self.token_norm(hidden_states).transpose(1, 2)
        hidden_states = hidden_states + self.token_mlp(token_input).transpose(1, 2)
        hidden_states = hidden_states.masked_fill(padding_mask, 0.0)
        hidden_states = hidden_states + self.channel_mlp(
            self.channel_norm(hidden_states)
        )
        return hidden_states.masked_fill(padding_mask, 0.0)


class MixerEncoder(nn.Module):
    def __init__(self, n_layers, sequence_length, hidden_size, token_mlp_size,
                 channel_mlp_size, dropout, layer_norm_eps):
        super().__init__()
        self.blocks = nn.ModuleList([
            MixerBlock(sequence_length, hidden_size, token_mlp_size,
                       channel_mlp_size, dropout, layer_norm_eps)
            for _ in range(n_layers)
        ])
        self.output_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)

    def forward(self, hidden_states, padding_mask):
        for block in self.blocks:
            hidden_states = block(hidden_states, padding_mask)
        hidden_states = self.output_norm(hidden_states)
        return hidden_states.masked_fill(padding_mask, 0.0)


class MMMLP(SequentialRecommender):
    r"""Multimodal MLP-Mixer adapted to RecBole 1.2.x.

    It replaces the unavailable raw-image pickle in the public code with
    pre-extracted float32 text and image feature matrices.
    """

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        self.logger = getLogger()
        self.hidden_size = config["hidden_size"]
        self.initializer_range = config["initializer_range"]
        self.loss_type = config["loss_type"]
        self.normalize_modal_features = config["normalize_modal_features"]
        feature_dim = config["feature_dim"]

        text_path = self._resolve_feature_path(
            config, config["text_feature_file"], config["text_feature_suffix"]
        )
        image_path = self._resolve_feature_path(
            config, config["image_feature_file"], config["image_feature_suffix"]
        )
        text_features = self._load_and_align_features(
            text_path, feature_dim, dataset, "text"
        )
        image_features = self._load_and_align_features(
            image_path, feature_dim, dataset, "image"
        )

        freeze_features = config["freeze_modal_features"]
        self.text_embedding = nn.Embedding.from_pretrained(
            text_features, freeze=freeze_features, padding_idx=0
        )
        self.image_embedding = nn.Embedding.from_pretrained(
            image_features, freeze=freeze_features, padding_idx=0
        )
        self.item_embedding = nn.Embedding(
            self.n_items, self.hidden_size, padding_idx=0
        )
        self.text_projection = nn.Linear(feature_dim, self.hidden_size)
        self.image_projection = nn.Linear(feature_dim, self.hidden_size)

        encoder_args = dict(
            n_layers=config["n_layers"], sequence_length=self.max_seq_length,
            hidden_size=self.hidden_size,
            token_mlp_size=config["token_mlp_size"],
            channel_mlp_size=config["channel_mlp_size"],
            dropout=config["hidden_dropout_prob"],
            layer_norm_eps=config["layer_norm_eps"],
        )
        self.item_mixer = MixerEncoder(**encoder_args)
        self.text_mixer = MixerEncoder(**encoder_args)
        self.image_mixer = MixerEncoder(**encoder_args)
        self.input_dropout = nn.Dropout(config["hidden_dropout_prob"])
        self.fusion = nn.Linear(self.hidden_size * 3, self.hidden_size)
        self.fusion_norm = nn.LayerNorm(
            self.hidden_size, eps=config["layer_norm_eps"]
        )
        self.fusion_dropout = nn.Dropout(config["hidden_dropout_prob"])

        if self.loss_type == "BPR":
            self.loss_fct = BPRLoss()
        elif self.loss_type == "CE":
            self.loss_fct = nn.CrossEntropyLoss()
        else:
            raise NotImplementedError("loss_type must be 'BPR' or 'CE'.")

        self.apply(self._init_weights)
        with torch.no_grad():
            self.text_embedding.weight.copy_(text_features)
            self.image_embedding.weight.copy_(image_features)

    @staticmethod
    def _resolve_feature_path(config, explicit_path, suffix):
        path = os.path.expanduser(explicit_path) if explicit_path else os.path.join(
            config["data_path"], "{}.{}".format(config["dataset"], suffix)
        )
        if not os.path.isfile(path):
            raise FileNotFoundError(
                "MMMLP feature file not found: {}. Set *_feature_file or place "
                "the file in the dataset directory.".format(path)
            )
        return path

    def _load_and_align_features(self, path, feature_dim, dataset, modality):
        raw = np.fromfile(path, dtype=np.float32)
        if raw.size % feature_dim:
            raise ValueError(
                "{} feature file {} has {} values, not divisible by {}.".format(
                    modality, path, raw.size, feature_dim
                )
            )
        raw = raw.reshape(-1, feature_dim)
        aligned = np.zeros((self.n_items, feature_dim), dtype=np.float32)
        missing_tokens = []
        for internal_id, token in enumerate(
                dataset.field2id_token[dataset.iid_field]):
            if internal_id == 0 or token == "[PAD]":
                continue
            try:
                feature_row = int(token)
            except (TypeError, ValueError):
                missing_tokens.append(str(token))
                continue
            if not 0 <= feature_row < raw.shape[0]:
                missing_tokens.append(str(token))
                continue
            aligned[internal_id] = raw[feature_row]
        if missing_tokens:
            raise ValueError(
                "Cannot align {} features for {} tokens (examples: {}). Numeric "
                "item tokens indexing feature rows are required.".format(
                    modality, len(missing_tokens), ", ".join(missing_tokens[:5])
                )
            )
        tensor = torch.from_numpy(aligned)
        if self.normalize_modal_features:
            tensor[1:] = F.normalize(tensor[1:], p=2, dim=-1)
        self.logger.info(
            "Loaded %s features: raw=%s, aligned=%s, path=%s",
            modality, tuple(raw.shape), tuple(tensor.shape), path
        )
        return tensor

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()
        if isinstance(module, nn.Embedding) and module.padding_idx is not None:
            module.weight.data[module.padding_idx].zero_()

    def forward(self, item_seq, item_seq_len):
        sequence_width = item_seq.size(1)
        if sequence_width > self.max_seq_length:
            raise ValueError(
                "Input sequence width {} exceeds MAX_ITEM_LIST_LENGTH {}.".format(
                    sequence_width, self.max_seq_length
                )
            )
        if sequence_width < self.max_seq_length:
            item_seq = F.pad(
                item_seq, (0, self.max_seq_length - sequence_width), value=0
            )
        padding_mask = item_seq.eq(0).unsqueeze(-1)
        item_input = self.input_dropout(self.item_embedding(item_seq))
        text_input = self.input_dropout(
            self.text_projection(self.text_embedding(item_seq))
        )
        image_input = self.input_dropout(
            self.image_projection(self.image_embedding(item_seq))
        )
        item_output = self.item_mixer(item_input, padding_mask)
        text_output = self.text_mixer(text_input, padding_mask)
        image_output = self.image_mixer(image_input, padding_mask)
        fused = torch.cat((item_output, text_output, image_output), dim=-1)
        fused = self.fusion_dropout(self.fusion_norm(self.fusion(fused)))
        fused = fused.masked_fill(padding_mask, 0.0)
        return self.gather_indexes(fused, item_seq_len - 1)

    def calculate_loss(self, interaction):
        seq_output = self.forward(
            interaction[self.ITEM_SEQ], interaction[self.ITEM_SEQ_LEN]
        )
        pos_items = interaction[self.POS_ITEM_ID]
        if self.loss_type == "BPR":
            neg_items = interaction[self.NEG_ITEM_ID]
            pos_score = torch.sum(seq_output * self.item_embedding(pos_items), dim=-1)
            neg_score = torch.sum(seq_output * self.item_embedding(neg_items), dim=-1)
            return self.loss_fct(pos_score, neg_score)
        logits = torch.matmul(seq_output, self.item_embedding.weight.transpose(0, 1))
        return self.loss_fct(logits, pos_items)

    def predict(self, interaction):
        seq_output = self.forward(
            interaction[self.ITEM_SEQ], interaction[self.ITEM_SEQ_LEN]
        )
        test_item = interaction[self.ITEM_ID]
        return torch.sum(seq_output * self.item_embedding(test_item), dim=-1)

    def full_sort_predict(self, interaction):
        seq_output = self.forward(
            interaction[self.ITEM_SEQ], interaction[self.ITEM_SEQ_LEN]
        )
        return torch.matmul(seq_output, self.item_embedding.weight.transpose(0, 1))
