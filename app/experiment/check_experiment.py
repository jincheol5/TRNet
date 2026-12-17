import argparse
import pandas as pd
from utils import *
from .config_info import *

def main(**kwargs):
    """
    0. Init Setting
    """
    ### unpack kwargs
    app_num=kwargs["app_num"]
    experiment_name=kwargs["experiment_name"]
    model_name=kwargs["model_name"]
    dataset_name=kwargs["dataset_name"]
    seed=kwargs["seed"]
    lr=kwargs["lr"]

    ### set mlflow manager
    mlflow_manager=MLFlowManager()
    mlflow_manager.set_experiment(experiment_name=experiment_name)
    
    match app_num:
        case 1:
            """
            check run_id
            """
            run_ids=mlflow_manager.search_run_ids(
                model_name=model_name,
                dataset_name=dataset_name,
                seed=seed,
                lr=lr
            )
            if run_ids is None:
                print(f"No run.")
            else:
                for run_id in run_ids:
                    print(run_id)

        case 2:
            """
            remove run
            """
            run_ids=mlflow_manager.search_run_ids(
                model_name=model_name,
                dataset_name=dataset_name,
                seed=seed,
                lr=lr
            )
            if run_ids is None:
                print(f"No run.")
            else:
                run_id=run_ids[0]
                mlflow_manager.delete_run(run_id=run_id)

        case 3:
            """
            check experiment result
            """
            models=[
                "TGAT","TGN","CAW-N","GraphMixer",
                "DyGFormer","CTAN","TPNet","ReaCH-TGN"
            ]
            datasets=[
                "CollegeMsg",
                "email-Eu-core-temporal",
                "soc-sign-bitcoinalpha",
                "soc-sign-bitcoinotc"
            ]
            seeds=[1,2,3]
            lrs=[0.0001,0.0005]

            ### set result_df
            experiment_name=kwargs["experiment_name"] 
            mlflow_manager=MLFlowManager()
            mlflow_manager.set_experiment(experiment_name=experiment_name)
            results=[]
            for model in models:
                for dataset in datasets:
                    for seed in seeds:
                        for lr in lrs:
                            run_ids=mlflow_manager.search_run_ids(
                                model_name=model,
                                dataset_name=dataset,
                                seed=seed,
                                lr=lr
                            )
                            run_id=run_ids[0]
                            run=mlflow_manager.get_run(run_id=run_id)
                            metrics=run.data.metrics
                            results.append(
                                {
                                    "Model":model,
                                    "Dataset":dataset,
                                    "Seed":seed,
                                    "LR":lr,
                                    "ACC":metrics["test_acc"],
                                    "AP":metrics["test_ap"],
                                    "AUC":metrics["test_auc"]
                                }
                            )
            result_df=pd.DataFrame(results)

            ### print result
            result_df=result_df.groupby(["Model","Dataset"])[["ACC","AP","AUC"]].agg(["mean","std"])
            print(result_df)

if __name__=="__main__":
    """
    Execute app
    """
    parser=argparse.ArgumentParser()
    parser.add_argument("--app_num",type=int,default=1)
    parser.add_argument("--experiment_name",type=str,default=f"TRNet")
    parser.add_argument("--model_name",type=str,choices=list(MODEL_REGISTRY),default=f"TGAT")
    parser.add_argument("--dataset_name",type=str,choices=list(DATASET_REGISTRY),default=f"CollegeMsg")
    parser.add_argument("--seed",type=int,choices=[1,2,3],default=1)
    parser.add_argument("--lr",type=float,choices=[0.0001,0.0005],default=0.0001)

    args=parser.parse_args()
    main(**vars(args))