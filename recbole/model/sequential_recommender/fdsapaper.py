"""Paper-aligned FDSA variant with Word2Vec-initialized text keyword features."""

from pathlib import Path

import numpy as np
import torch

from recbole.model.sequential_recommender.fdsa import FDSA
from recbole.utils import FeatureType


class FDSAPaper(FDSA):
    """FDSA with category, brand and topical-keyword features.

    The parent implementation remains unchanged. This variant only initializes
    the ``text_keyword`` token embeddings from the Word2Vec vectors produced
    by ``scripts/prepare_fdsa_paper_scientific.py``.
    """

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        self._initialize_word2vec(config, dataset)

    def _initialize_word2vec(self, config, dataset):
        vector_path = config["text_word2vec_path"]
        field_name = config["text_word2vec_field"]
        if not vector_path:
            return
        if field_name not in self.selected_features:
            raise ValueError(f"{field_name} must be listed in selected_features.")
        if dataset.field2type[field_name] != FeatureType.TOKEN_SEQ:
            raise ValueError(f"{field_name} must be a token_seq field.")

        vector_path = Path(vector_path)
        if not vector_path.is_file():
            raise FileNotFoundError(f"Word2Vec vectors not found: {vector_path}")
        payload = np.load(vector_path)
        tokens = payload["tokens"].tolist()
        vectors = payload["vectors"].astype(np.float32)
        if vectors.shape[1] != self.hidden_size:
            raise ValueError(
                f"Word2Vec dim {vectors.shape[1]} must equal hidden_size {self.hidden_size}."
            )

        token_seq_features = [
            feature
            for feature in self.selected_features
            if dataset.field2type[feature] == FeatureType.TOKEN_SEQ
        ]
        feature_index = token_seq_features.index(field_name)
        embedding = self.feature_embed_layer.token_seq_embedding_table["item"][feature_index]
        token_to_vector = dict(zip(tokens, vectors))
        with torch.no_grad():
            for token, internal_id in dataset.field2token_id[field_name].items():
                vector = token_to_vector.get(str(token))
                if vector is not None:
                    embedding.weight[internal_id].copy_(torch.from_numpy(vector).to(embedding.weight.device))
        if config["freeze_text_word2vec"]:
            embedding.weight.requires_grad_(False)
