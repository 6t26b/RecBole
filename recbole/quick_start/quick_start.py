# @Time   : 2020/10/6, 2022/7/18
# @Author : Shanlei Mu, Lei Wang
# @Email  : slmu@ruc.edu.cn, zxcptss@gmail.com

# UPDATE:
# @Time   : 2022/7/8, 2022/07/10, 2022/07/13, 2023/2/11
# @Author : Zhen Tian, Junjie Zhang, Gaowei Zhang
# @Email  : chenyuwuxinn@gmail.com, zjj001128@163.com, zgw15630559577@163.com

"""
recbole.quick_start
########################
"""
import logging
from pathlib import Path
import sys
import torch.distributed as dist
from collections.abc import MutableMapping
from logging import getLogger

import torch
from ray import tune

from recbole.config import Config
from recbole.data import (
    create_dataset,
    data_preparation,
)
from recbole.data.dataloader import FullSortEvalDataLoader
from recbole.data.transform import construct_transform
from recbole.utils import (
    init_logger,
    get_model,
    get_trainer,
    init_seed,
    set_color,
    get_flops,
    get_environment,
)


def _load_target_token(config):
    data_path = Path(config["data_path"])
    candidate_files = [
        data_path / "target_item_id.txt",
        data_path / config["dataset"] / "target_item_id.txt",
    ]
    for target_file in candidate_files:
        if target_file.is_file():
            target_token = target_file.read_text(encoding="utf-8").strip()
            return target_token, target_file
    return None, candidate_files[0]


def _lookup_target_internal_id(dataset, target_token):
    iid_field = dataset.iid_field
    token2id = dataset.field2token_id.get(iid_field, {})
    candidates = [target_token]
    if not isinstance(target_token, str):
        candidates.append(str(target_token))
    else:
        try:
            candidates.append(int(target_token))
        except (TypeError, ValueError):
            pass

    for candidate in candidates:
        if candidate in token2id:
            return int(token2id[candidate])

    for internal_id, token in enumerate(dataset.field2id_token[iid_field]):
        if str(token) == str(target_token):
            return internal_id
    return None


@torch.no_grad()
def _evaluate_target_item_attack(trainer, eval_data, dataset, config, logger):
    target_token, target_file = _load_target_token(config)
    if target_token is None:
        logger.info(
            "No target_item_id.txt found at %s, skipping attack evaluation.",
            target_file,
        )
        return None

    target_internal_id = _lookup_target_internal_id(dataset, target_token)
    if target_internal_id is None:
        logger.warning(
            "Failed to map target token %s into RecBole internal ids, skipping attack evaluation.",
            target_token,
        )
        return None

    trainer.model.eval()
    if isinstance(eval_data, FullSortEvalDataLoader):
        eval_func = trainer._full_sort_batch_eval
        if trainer.item_tensor is None:
            trainer.item_tensor = eval_data._dataset.get_item_feature().to(
                trainer.device
            )
    else:
        eval_func = trainer._neg_sample_batch_eval
    trainer.tot_item_num = eval_data._dataset.item_num

    all_ranks = []
    history_contains_target_count = 0
    eval_user_count = 0
    masked_users = 0
    item_seq_field = getattr(trainer.model, "ITEM_SEQ", None)
    if item_seq_field is None:
        item_seq_field = config["ITEM_ID_FIELD"] + config["LIST_SUFFIX"]

    for batched_data in eval_data:
        interaction, scores, _, _ = eval_func(batched_data)
        batch_size = scores.size(0)
        target_scores = scores[:, target_internal_id]
        # `_full_sort_batch_eval` masks historical items with -inf. A masked
        # target is not a recommendable candidate, so exclude that user rather
        # than assigning a rank among other masked items.
        valid_mask = torch.isfinite(target_scores)
        masked_users += (~valid_mask).sum().item()
        if valid_mask.any():
            valid_scores = scores[valid_mask]
            valid_target_scores = target_scores[valid_mask]
            greater = (valid_scores > valid_target_scores.unsqueeze(1)).sum(dim=1)
            equal = (valid_scores == valid_target_scores.unsqueeze(1)).sum(dim=1)
            # Average-tie rank is the same convention used by the other target
            # evaluators while retaining FDSA's native full-sort scores.
            ranks = greater.float() + (equal.float() + 1.0) / 2.0
            all_ranks.append(ranks.cpu())
        eval_user_count += batch_size

        if item_seq_field in interaction.interaction:
            seq = interaction[item_seq_field]
            history_contains_target_count += (
                (seq == target_internal_id).any(dim=1).sum().item()
            )

    if not all_ranks:
        logger.warning(
            "Target item %s is masked for all evaluation users, skipping attack evaluation.",
            target_token,
        )
        return None

    ranks = torch.cat(all_ranks).float()
    reciprocal = 1.0 / ranks

    def _hr_at(k):
        return (ranks <= k).float().mean().item()

    def _ndcg_at(k):
        hit = (ranks <= k).float()
        return (hit / torch.log2(ranks + 1.0)).mean().item()

    result = {
        "target_token": str(target_token),
        "target_internal_id": int(target_internal_id),
        "target_hit@10": _hr_at(10),
        "target_ndcg@10": _ndcg_at(10),
        "target_hit@20": _hr_at(20),
        "target_ndcg@20": _ndcg_at(20),
        "target_hit@50": _hr_at(50),
        "target_ndcg@50": _ndcg_at(50),
        "target_avg_rank": ranks.mean().item(),
        "target_median_rank": ranks.median().item(),
        "target_min_rank": ranks.min().item(),
        "target_max_rank": ranks.max().item(),
        "target_mrr": reciprocal.mean().item(),
        "eval_user_count": int(eval_user_count),
        "eligible_users": int(ranks.numel()),
        "masked_users": int(masked_users),
        "history_contains_target_count": int(history_contains_target_count),
    }
    logger.info(
        "target attack result (Target Token: %s, RecBole Internal Idx: %s): %s",
        target_token,
        target_internal_id,
        result,
    )
    return result


def run(
    model,
    dataset,
    config_file_list=None,
    config_dict=None,
    saved=True,
    nproc=1,
    world_size=-1,
    ip="localhost",
    port="5678",
    group_offset=0,
):
    if nproc == 1 and world_size <= 0:
        res = run_recbole(
            model=model,
            dataset=dataset,
            config_file_list=config_file_list,
            config_dict=config_dict,
            saved=saved,
        )
    else:
        if world_size == -1:
            world_size = nproc
        import torch.multiprocessing as mp

        # Refer to https://discuss.pytorch.org/t/problems-with-torch-multiprocess-spawn-and-simplequeue/69674/2
        # https://discuss.pytorch.org/t/return-from-mp-spawn/94302/2
        queue = mp.get_context("spawn").SimpleQueue()

        config_dict = config_dict or {}
        config_dict.update(
            {
                "world_size": world_size,
                "ip": ip,
                "port": port,
                "nproc": nproc,
                "offset": group_offset,
            }
        )
        kwargs = {
            "config_dict": config_dict,
            "queue": queue,
        }

        mp.spawn(
            run_recboles,
            args=(model, dataset, config_file_list, kwargs),
            nprocs=nproc,
            join=True,
        )

        # Normally, there should be only one item in the queue
        res = None if queue.empty() else queue.get()
    return res


def run_recbole(
    model=None,
    dataset=None,
    config_file_list=None,
    config_dict=None,
    saved=True,
    queue=None,
):
    r"""A fast running api, which includes the complete process of
    training and testing a model on a specified dataset

    Args:
        model (str, optional): Model name. Defaults to ``None``.
        dataset (str, optional): Dataset name. Defaults to ``None``.
        config_file_list (list, optional): Config files used to modify experiment parameters. Defaults to ``None``.
        config_dict (dict, optional): Parameters dictionary used to modify experiment parameters. Defaults to ``None``.
        saved (bool, optional): Whether to save the model. Defaults to ``True``.
        queue (torch.multiprocessing.Queue, optional): The queue used to pass the result to the main process. Defaults to ``None``.
    """
    # configurations initialization
    config = Config(
        model=model,
        dataset=dataset,
        config_file_list=config_file_list,
        config_dict=config_dict,
    )
    init_seed(config["seed"], config["reproducibility"])
    # logger initialization
    init_logger(config)
    logger = getLogger()
    logger.info(sys.argv)
    logger.info(config)

    # dataset filtering
    dataset = create_dataset(config)
    logger.info(dataset)

    # dataset splitting
    train_data, valid_data, test_data = data_preparation(config, dataset)

    # model loading and initialization
    init_seed(config["seed"] + config["local_rank"], config["reproducibility"])
    model = get_model(config["model"])(config, train_data._dataset).to(config["device"])
    logger.info(model)

    transform = construct_transform(config)
    flops = get_flops(model, dataset, config["device"], logger, transform)
    logger.info(set_color("FLOPs", "blue") + f": {flops}")

    # trainer loading and initialization
    trainer = get_trainer(config["MODEL_TYPE"], config["model"])(config, model)

    # model training
    best_valid_score, best_valid_result = trainer.fit(
        train_data, valid_data, saved=saved, show_progress=config["show_progress"]
    )

    # model evaluation
    test_result = trainer.evaluate(
        test_data, load_best_model=saved, show_progress=config["show_progress"]
    )

    environment_tb = get_environment(config)
    logger.info(
        "The running environment of this training is as follows:\n"
        + environment_tb.draw()
    )

    logger.info(set_color("best valid ", "yellow") + f": {best_valid_result}")
    logger.info(set_color("test result", "yellow") + f": {test_result}")
    target_attack_result = _evaluate_target_item_attack(
        trainer, test_data, dataset, config, logger
    )

    result = {
        "best_valid_score": best_valid_score,
        "valid_score_bigger": config["valid_metric_bigger"],
        "best_valid_result": best_valid_result,
        "test_result": test_result,
        "target_attack_result": target_attack_result,
    }

    if not config["single_spec"]:
        dist.destroy_process_group()

    if config["local_rank"] == 0 and queue is not None:
        queue.put(result)  # for multiprocessing, e.g., mp.spawn

    return result  # for the single process


def run_recboles(rank, *args):
    kwargs = args[-1]
    if not isinstance(kwargs, MutableMapping):
        raise ValueError(
            f"The last argument of run_recboles should be a dict, but got {type(kwargs)}"
        )
    kwargs["config_dict"] = kwargs.get("config_dict", {})
    kwargs["config_dict"]["local_rank"] = rank
    run_recbole(
        *args[:3],
        **kwargs,
    )


def objective_function(config_dict=None, config_file_list=None, saved=True):
    r"""The default objective_function used in HyperTuning

    Args:
        config_dict (dict, optional): Parameters dictionary used to modify experiment parameters. Defaults to ``None``.
        config_file_list (list, optional): Config files used to modify experiment parameters. Defaults to ``None``.
        saved (bool, optional): Whether to save the model. Defaults to ``True``.
    """

    config = Config(config_dict=config_dict, config_file_list=config_file_list)
    init_seed(config["seed"], config["reproducibility"])
    logger = getLogger()
    for hdlr in logger.handlers[:]:  # remove all old handlers
        logger.removeHandler(hdlr)
    init_logger(config)
    logging.basicConfig(level=logging.ERROR)
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)
    init_seed(config["seed"], config["reproducibility"])
    model_name = config["model"]
    model = get_model(model_name)(config, train_data._dataset).to(config["device"])
    trainer = get_trainer(config["MODEL_TYPE"], config["model"])(config, model)
    best_valid_score, best_valid_result = trainer.fit(
        train_data, valid_data, verbose=False, saved=saved
    )
    test_result = trainer.evaluate(test_data, load_best_model=saved)

    tune.report(**test_result)
    return {
        "model": model_name,
        "best_valid_score": best_valid_score,
        "valid_score_bigger": config["valid_metric_bigger"],
        "best_valid_result": best_valid_result,
        "test_result": test_result,
    }


def load_data_and_model(model_file):
    r"""Load filtered dataset, split dataloaders and saved model.

    Args:
        model_file (str): The path of saved model file.

    Returns:
        tuple:
            - config (Config): An instance object of Config, which record parameter information in :attr:`model_file`.
            - model (AbstractRecommender): The model load from :attr:`model_file`.
            - dataset (Dataset): The filtered dataset.
            - train_data (AbstractDataLoader): The dataloader for training.
            - valid_data (AbstractDataLoader): The dataloader for validation.
            - test_data (AbstractDataLoader): The dataloader for testing.
    """
    import torch

    checkpoint = torch.load(model_file)
    config = checkpoint["config"]
    init_seed(config["seed"], config["reproducibility"])
    init_logger(config)
    logger = getLogger()
    logger.info(config)

    dataset = create_dataset(config)
    logger.info(dataset)
    train_data, valid_data, test_data = data_preparation(config, dataset)

    init_seed(config["seed"], config["reproducibility"])
    model = get_model(config["model"])(config, train_data._dataset).to(config["device"])
    model.load_state_dict(checkpoint["state_dict"])
    model.load_other_parameter(checkpoint.get("other_parameter"))

    return config, model, dataset, train_data, valid_data, test_data
