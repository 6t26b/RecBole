#!/usr/bin/env python3
"""Train skip-gram Word2Vec vectors for FDSAPaper topical keywords."""

import argparse
import gzip
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


TOKEN_RE = re.compile(r"[a-z][a-z0-9]+")


def tokenize(value):
    return TOKEN_RE.findall(re.sub(r"<[^>]+>", " ", str(value).lower()))


def document(row):
    description = row.get('description', '')
    if isinstance(description, list):
        description = ' '.join(str(part) for part in description)
    return tokenize(f"{row.get('title', '')} {description}")[:160]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--metadata', default='/home/whw/mnt/TQF1/Scientificprocess/meta_Industrial_and_Scientific.json.gz')
    parser.add_argument('--item2index', default='/home/whw/mnt/TQF1/UniSRec/dataset/downstream/Scientific_mm_full/Scientific_mm_full.item2index')
    parser.add_argument('--vectors', default='/home/whw/mnt/TQF1/RecBole/recbole/dataset_example/Scientific_mm_full_fdsa_paper/text_keyword_word2vec.npz')
    parser.add_argument('--dim', type=int, default=100)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--window', type=int, default=3)
    parser.add_argument('--negative-samples', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=4096)
    parser.add_argument('--max-centers-per-doc', type=int, default=32)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed', type=int, default=2020)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    # The first generated file may contain an object-dtype vocabulary on older
    # NumPy versions. It is created locally by the paired preparation script.
    payload = np.load(args.vectors, allow_pickle=True)
    vocab = payload['tokens'].tolist()
    if payload['vectors'].shape[1] != args.dim:
        raise ValueError('Vector dimension does not match --dim.')
    word_to_id = {word: index for index, word in enumerate(vocab)}
    needed_asins = {line.split('\t')[0] for line in Path(args.item2index).read_text().splitlines()}

    corpus = []
    counts = np.zeros(len(vocab), dtype=np.int64)
    with gzip.open(args.metadata, 'rt', encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            if row.get('asin') not in needed_asins:
                continue
            ids = [word_to_id[word] for word in document(row) if word in word_to_id]
            if len(ids) >= 2:
                corpus.append(ids)
                np.add.at(counts, ids, 1)

    centers, contexts = [], []
    for ids in corpus:
        positions = np.arange(len(ids))
        if len(positions) > args.max_centers_per_doc:
            positions = rng.choice(positions, size=args.max_centers_per_doc, replace=False)
        for pos in positions:
            low, high = max(0, pos - args.window), min(len(ids), pos + args.window + 1)
            for context_pos in range(low, high):
                if context_pos != pos:
                    centers.append(ids[pos])
                    contexts.append(ids[context_pos])
    centers = np.asarray(centers, dtype=np.int64)
    contexts = np.asarray(contexts, dtype=np.int64)
    if centers.size == 0:
        raise RuntimeError('No Word2Vec training pairs were constructed.')

    device = torch.device(args.device)
    input_embedding = torch.nn.Embedding(len(vocab), args.dim).to(device)
    output_embedding = torch.nn.Embedding(len(vocab), args.dim).to(device)
    optimizer = torch.optim.Adam([*input_embedding.parameters(), *output_embedding.parameters()], lr=0.003)
    probabilities = counts.astype(np.float64) ** 0.75
    probabilities = probabilities / probabilities.sum()

    for epoch in range(args.epochs):
        order = rng.permutation(len(centers))
        total_loss = 0.0
        for start in range(0, len(order), args.batch_size):
            batch = order[start:start + args.batch_size]
            center = torch.as_tensor(centers[batch], device=device)
            context = torch.as_tensor(contexts[batch], device=device)
            negative = torch.as_tensor(
                rng.choice(len(vocab), size=(len(batch), args.negative_samples), p=probabilities),
                device=device,
            )
            center_vector = input_embedding(center)
            positive_score = (center_vector * output_embedding(context)).sum(dim=-1)
            negative_score = torch.bmm(output_embedding(negative), center_vector.unsqueeze(-1)).squeeze(-1)
            loss = -(F.logsigmoid(positive_score) + F.logsigmoid(-negative_score).sum(dim=-1)).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        print(f'epoch={epoch + 1}/{args.epochs} loss={total_loss / len(centers):.6f}', flush=True)

    np.savez_compressed(args.vectors, tokens=np.asarray(vocab), vectors=input_embedding.weight.detach().cpu().numpy().astype(np.float32))
    print(f'Saved Word2Vec vectors: {args.vectors} pairs={len(centers)} vocab={len(vocab)}')


if __name__ == '__main__':
    main()
