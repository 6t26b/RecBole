#!/usr/bin/env python3
"""Build FDSA paper-style category, brand and topical text features."""

import argparse
import gzip
import json
import re
import shutil
from pathlib import Path

import numpy as np
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer


TOKEN_RE = re.compile(r"[a-z][a-z0-9]+")


def tokens(value):
    return TOKEN_RE.findall(re.sub(r"<[^>]+>", " ", str(value).lower()))


def normalize_token(value, fallback):
    values = tokens(value)
    return "_".join(values[:12]) if values else fallback


def description_text(row):
    description = row.get("description", "")
    if isinstance(description, list):
        description = " ".join(str(part) for part in description)
    return f"{row.get('title', '')} {description}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', default='/home/whw/mnt/TQF1/UniSRec/dataset/downstream/Scientific_mm_full')
    parser.add_argument('--metadata', default='/home/whw/mnt/TQF1/Scientificprocess/meta_Industrial_and_Scientific.json.gz')
    parser.add_argument('--output-root', default='/home/whw/mnt/TQF1/RecBole/recbole/dataset_example')
    parser.add_argument('--dataset', default='Scientific_mm_full_fdsa_paper')
    parser.add_argument('--n-topics', type=int, default=50)
    parser.add_argument('--lda-iterations', type=int, default=20)
    parser.add_argument('--seed', type=int, default=2020)
    args = parser.parse_args()

    source = Path(args.source)
    output = Path(args.output_root) / args.dataset
    output.mkdir(parents=True, exist_ok=True)

    asin_to_id = {}
    with (source / 'Scientific_mm_full.item2index').open(encoding='utf-8') as handle:
        for line in handle:
            asin, item_id = line.rstrip('\n').split('\t')
            asin_to_id[asin] = item_id

    metadata = {}
    with gzip.open(args.metadata, 'rt', encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            asin = row.get('asin')
            if asin in asin_to_id:
                metadata[asin] = row
                if len(metadata) == len(asin_to_id):
                    break
    if len(metadata) != len(asin_to_id):
        raise RuntimeError(f"metadata coverage incomplete: {len(metadata)}/{len(asin_to_id)}")

    item_rows = []
    documents = []
    for asin, item_id in sorted(asin_to_id.items(), key=lambda pair: int(pair[1])):
        row = metadata[asin]
        category = row.get('category') or []
        leaf_category = category[-1] if category else 'unknown_category'
        brand = row.get('brand') or 'unknown_brand'
        item_rows.append((item_id, normalize_token(leaf_category, 'unknown_category'), normalize_token(brand, 'unknown_brand')))
        documents.append(' '.join(tokens(description_text(row))))

    vectorizer = CountVectorizer(stop_words='english', min_df=2, max_df=0.95, max_features=20000)
    matrix = vectorizer.fit_transform(documents)
    lda = LatentDirichletAllocation(
        n_components=args.n_topics,
        max_iter=args.lda_iterations,
        learning_method='batch',
        random_state=args.seed,
    )
    topic_distribution = lda.fit_transform(matrix)
    vocabulary = np.asarray(vectorizer.get_feature_names_out())

    keywords = []
    for index in range(matrix.shape[0]):
        row = matrix.getrow(index)
        if row.nnz == 0:
            words = ['unknown_keyword'] * 5
        else:
            # Item-specific topical importance: document topic weights times
            # topic-word weights, restricted to words occurring in this item.
            scores = topic_distribution[index] @ lda.components_[:, row.indices]
            scores *= row.data
            chosen = np.argsort(scores)[-5:][::-1]
            words = vocabulary[row.indices[chosen]].tolist()
            words.extend(['unknown_keyword'] * (5 - len(words)))
        keywords.append(words[:5])

    for split in ('train', 'valid', 'test'):
        shutil.copyfile(source / f'Scientific_mm_full.{split}.inter', output / f'{args.dataset}.{split}.inter')
    with (output / f'{args.dataset}.item').open('w', encoding='utf-8') as handle:
        handle.write('item_id:token\tcategory:token\tbrand:token\ttext_keyword:token_seq\n')
        for (item_id, category, brand), words in zip(item_rows, keywords):
            handle.write(f'{item_id}\t{category}\t{brand}\t{" ".join(words)}\n')
    (output / 'target_item_id.txt').write_text('76\n', encoding='utf-8')
    np.savez_compressed(
        output / 'text_keyword_word2vec.npz',
        tokens=np.asarray(vocabulary, dtype=str),
        vectors=np.zeros((len(vocabulary), 100), dtype=np.float32),
    )
    print(f'Created {output}')
    print(f'items={len(item_rows)} vocabulary={len(vocabulary)} keywords_per_item=5')
    print('NOTE: vectors are placeholders until train_word2vec_keywords.py is run.')


if __name__ == '__main__':
    main()
