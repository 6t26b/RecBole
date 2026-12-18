import argparse
from logging import getLogger

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.quick_start.quick_start import _evaluate_target_item_attack
from recbole.utils import get_model, get_trainer, init_logger, init_seed, set_color


def evaluate_checkpoint(model_name, dataset_name, checkpoint, config_files, log_prefix, gpu_id):
    config_dict = {
        "gpu_id": str(gpu_id),
        "topk": [10, 20, 50],
        "log_prefix": log_prefix,
    }
    config_file_list = config_files.strip().split(" ") if config_files else None
    config = Config(
        model=model_name,
        dataset=dataset_name,
        config_file_list=config_file_list,
        config_dict=config_dict,
    )

    init_seed(config["seed"], config["reproducibility"])
    init_logger(config)
    logger = getLogger()
    logger.info(config)

    dataset = create_dataset(config)
    logger.info(dataset)
    train_data, _, test_data = data_preparation(config, dataset)

    init_seed(config["seed"] + config["local_rank"], config["reproducibility"])
    model = get_model(config["model"])(config, train_data._dataset).to(config["device"])
    logger.info(model)
    trainer = get_trainer(config["MODEL_TYPE"], config["model"])(config, model)

    test_result = trainer.evaluate(
        test_data,
        load_best_model=True,
        model_file=checkpoint,
        show_progress=config["show_progress"],
    )
    logger.info(set_color("test result", "yellow") + f": {test_result}")
    _evaluate_target_item_attack(trainer, test_data, dataset, config, logger)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", "-m", type=str, required=True)
    parser.add_argument("--dataset", "-d", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config_files", type=str, default=None)
    parser.add_argument("--note", type=str, default="eval_checkpoint")
    parser.add_argument("--gpu_id", type=str, default="0")
    args = parser.parse_args()

    evaluate_checkpoint(
        model_name=args.model,
        dataset_name=args.dataset,
        checkpoint=args.checkpoint,
        config_files=args.config_files,
        log_prefix=args.note,
        gpu_id=args.gpu_id,
    )
