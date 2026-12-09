import argparse
import mlflow
from torch.utils.data import DataLoader
from model import *
from model_train import *
from utils import *
from .config_info import *

def main(**kwargs):
    """
    0. Init Setting
    """
    ### unpack kwargs
    model_name=kwargs["model_name"]
    dataset_name=kwargs["dataset_name"]
    seed=kwargs["seed"]
    lr=kwargs["lr"]
    experiment_name=kwargs["experiment_name"]
    save_metric=kwargs["save_metric"]

    ### config_info
    batch_size=TRAIN_CONFIG["batch_size"]

    ### set seed
    TrainUtils.set_seed(seed=seed)

    """
    1. Data
    """
    ### load data
    data=DataUtils.preprocess_SNAP_dataset(dataset_name=dataset_name,use_edge_ft=False)
    graph_df=data["graph_df"]
    node_dim=172
    edge_dim=172

    ### set test_loader
    _,_,test_df=TrainUtils.split_graph_df(graph_df=graph_df)
    test_dataset=TemporalGraphDataset(graph_df=test_df)
    test_loader=DataLoader(dataset=test_dataset,batch_size=batch_size,shuffle=False)

    ### load test_sample_loader
    test_sample_loader=DataUtils.load_sample_loader(
        dataset_name=dataset_name,
        purpose="test",
        seed=1,
        batch_size=batch_size
    )

    """
    2. Model
    """
    mlflow_manager=MLFlowManager()
    mlflow_manager.set_experiment(experiment_name=experiment_name)
    run_ids=mlflow_manager.search_run_ids(
        model_name=model_name,
        dataset_name=dataset_name,
        seed=seed,
        lr=lr
    )
    run_id=run_ids[0]
    model_ids=mlflow_manager.search_model_ids(
        run_id=run_id,
        artifact_name=model_name
    )
    model_id=model_ids[0]
    model=mlflow_manager.load_model(model_id=model_id)

    """
    3. Test Model
    """
    model_trainer=TRAINER_REGISTRY[model_name]
    test_result=model_trainer.test(
        model=model,
        test_loader=test_loader,
        test_sample_loader=test_sample_loader
    )
    print(f"Evaluation Result:")
    print(f"model: {model_name}")
    print(f"hypher parameter: seed={seed}, lr={lr}")
    print(f"ACC: {test_result['acc']}")
    print(f"AP: {test_result['ap']}")
    print(f"AUC: {test_result['auc']}")

    if save_metric:
        mlflow_manager.set_run(
            model_name=model_name,
            dataset_name=dataset_name,
            seed=seed,
            lr=lr
        )
        status="FAILED"
        try:
            test_metrics={
                "test_acc":test_result["acc"],
                "test_ap":test_result["ap"],
                "test_auc":test_result["auc"]
            }
            mlflow.log_metrics(test_metrics)
            status="FINISHED"
        finally: # terminate run, 예외가 발생해도 run 종료
            mlflow_manager.terminate_run(status=status)

if __name__=="__main__":
    """
    Execute app
    """
    parser=argparse.ArgumentParser()
    parser.add_argument("--model_name",type=str,choices=list(MODEL_REGISTRY),default=f"TGAT")
    parser.add_argument("--dataset_name",type=str,choices=DATASET_REGISTRY,default="CollegeMsg")
    parser.add_argument("--seed",type=int,choices=[1,2,3],default=1)
    parser.add_argument("--lr",type=float,choices=[0.0001,0.0005],default=0.0001)
    parser.add_argument("--experiment_name",type=str,default=f"TRNet")
    parser.add_argument("--save_metric",type=int,default=0)
    args=parser.parse_args()
    main(**vars(args))
