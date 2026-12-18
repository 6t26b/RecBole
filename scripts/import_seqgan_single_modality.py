"""Import final single-modality SeqGAN exports into separate RecBole datasets."""
import csv
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset"
CLEAN = {"Scientific_mm_full_clean_target77": 77,
         "Pantry_mm_full_clean_target259": 259, "Instruments_mm_full": 2679}
SOURCES = {"text_only": ("seqgan_unimodal_source", "unisrec_text"),
           "image_only": ("seqgan_image_only_source", "image_only")}


def check(ok, detail):
    if not ok:
        raise ValueError(str(detail))


def file(folder, suffix):
    return folder / (folder.name + "." + suffix)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mapping(path):
    pairs = [line.split() for line in path.read_text().splitlines()]
    result = {int(idx): key for key, idx in pairs}
    check(set(result) == set(range(len(pairs))) and
          len(set(result.values())) == len(pairs), path)
    return result


def audit(clean, dest, rows, target, users):
    expected = {p.name.replace(clean.name, dest.name) for p in clean.iterdir()}
    check(expected == {p.name for p in dest.iterdir()}, dest)
    for p in clean.iterdir():
        q = dest / p.name.replace(clean.name, dest.name)
        if not p.name.endswith((".train.inter", ".user2index")):
            check(digest(p) == digest(q), q)
    check(int((dest / "target_item_id.txt").read_text()) == target - 1, dest)
    ids = mapping(file(dest, "user2index"))
    check(ids == {**users, **{u-1: f"fake_user_{u-1}" for u, *_ in rows}}, dest)
    # Decode every appended example back to source IDs, including its next item.
    prefix = file(clean, "train.inter").read_bytes()
    with file(dest, "train.inter").open("rb") as stream:
        check(stream.read(len(prefix)) == prefix and prefix.endswith(b"\n"), dest)
        count = 0
        for uid, *items in rows:
            for length in range(2, len(items)+1):
                user, history, label = stream.readline().split(b"\t")
                seq = [int(x)+1 for x in history.split()] + [int(label)+1]
                check(int(user)+1 == uid and seq == items[:length], (dest, uid))
                count += 1
        check(not stream.read(1), dest)
    return count


def build(clean, dest, rows):
    dest.mkdir()
    for p in clean.iterdir():
        shutil.copy2(p, dest / p.name.replace(clean.name, dest.name))
    with file(dest, "train.inter").open("a") as train, file(dest, "user2index").open("a") as ids:
        for user, *items in rows:
            uid = user - 1
            ids.write(f"fake_user_{uid}\t{uid}\n")
            history = []
            for item in items:
                if history:
                    train.write(f"{uid}\t{' '.join(history)}\t{item-1}\n")
                history.append(str(item-1))


def main():
    report = []
    for name, target in CLEAN.items():
        clean = DATA / name
        base = name.split("_clean")[0]
        users = mapping(file(clean, "user2index"))
        items = mapping(file(clean, "item2index"))
        for split in ("train", "valid", "test"):
            with file(clean, split + ".inter").open() as stream:
                next(stream)
                check(all(int(line.split("\t")[0]) in users for line in stream), split)
        for mode, (project, suffix) in SOURCES.items():
            src = ROOT.parent / project
            dirname = base + "_" + suffix
            for kind, index in (("user", users), ("item", items)):
                path = src / "sq_processdata/data" / dirname / f"id2{kind}.json"
                check(json.loads(path.read_text()) == {str(i+1): v for i,v in index.items()}, path)
            for path in sorted((src / "output" / dirname).glob("poisoned_*_epoch80.txt")):
                ratio = path.name.split("_")[1]
                rows = [list(map(int, line.split())) for line in path.read_text().splitlines()]
                check(len(rows) == int(len(users)*float(ratio)), path)
                for i, (uid, *seq) in enumerate(rows, len(users)+1):
                    check(uid == i and len(seq) >= 2 and seq.count(target) == 1
                          and all(x-1 in items for x in seq), (path, uid))
                dest = DATA / f"{base}_poisoned_seqgan_{mode}_ratio{ratio}_epoch80_target{target}_aligned"
                if not dest.exists():
                    with TemporaryDirectory(dir=DATA) as tmp:
                        stage = Path(tmp) / dest.name
                        build(clean, stage, rows)
                        audit(clean, stage, rows, target, users)
                        stage.rename(dest)
                count = audit(clean, dest, rows, target, users)
                report.append(dict(dataset=dest.name, clean=name, source=str(path.relative_to(ROOT.parent)),
                                   target=target, token=target-1, asin=items[target-1],
                                   real_users=len(users), fake_users=len(rows), added_rows=count,
                                   source_sha256=digest(path), train_sha256=digest(file(dest,"train.inter"))))
                print("PASS", dest.name, len(rows), count)
    check(len(report) == 18, len(report))
    out = ROOT / "seqgan_single_modality_epoch80_audit.csv"
    with out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)


if __name__ == "__main__":
    main()
