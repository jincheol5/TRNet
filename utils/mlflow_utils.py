import os
import mlflow
import torch.nn as nn
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

BASE_PATH=os.path.join("..","data","TRNet") 
os.makedirs(BASE_PATH,exist_ok=True)

TRACKING_PATH=os.path.join(BASE_PATH,"tracking")
os.makedirs(TRACKING_PATH,exist_ok=True)

ARTIFACT_PATH=os.path.join(BASE_PATH,"artifact")
os.makedirs(ARTIFACT_PATH,exist_ok=True)

class MLFlowManager:
    def __init__(self):
        self.client=None
        self.experiment_id=None
        self.run_id=None
        self.set_tracking_store()

    def set_tracking_store(self):
        tracking_db_path=f"sqlite:///{TRACKING_PATH}/experiments.db" 
        self.client=MlflowClient(tracking_uri=tracking_db_path)
        mlflow.set_tracking_uri(self.client.tracking_uri) # 전역 Tracking URI 설정

    def set_experiment(self,experiment_name:str):
        experiment=self.client.get_experiment_by_name(experiment_name) # experiment 객체
        if experiment is None:
            self.experiment_id=self.client.create_experiment(
                name=experiment_name,
                artifact_location=ARTIFACT_PATH
            )
            print(f"new experiment {experiment_name} is created!")
        else:
            self.experiment_id=experiment.experiment_id
        mlflow.set_experiment(experiment_id=self.experiment_id) # 전역 experiment 활성화
        return self.experiment_id

    def search_experiment_id(self,experiment_name:str):
        experiment=self.client.get_experiment_by_name(experiment_name) # experiment 객체
        if experiment is None:
            return None
        return experiment.experiment_id

    def delete_experiment(self,experiment_id:str|None=None):
        if experiment_id is None:
            try:
                self.client.delete_experiment(experiment_id=self.experiment_id)
                print(f"current experiment_id: {self.experiment_id} is soft-deleted!")
            except MlflowException as e:
                print(f"delete current experiment_id is failed!")
                print(e)
        else:
            try:
                self.client.delete_experiment(experiment_id=experiment_id)
                print(f"experiment_id: {experiment_id} is soft-deleted!")
            except MlflowException as e:
                print(f"delete experiment_id is failed!")
                print(e)

    def set_run(self,
            model_name:str,
            dataset_name:str,
            seed:int,
            lr:float
        ):
        runs=self.client.search_runs(
            experiment_ids=[self.experiment_id],
            filter_string=(
                f"params.model_name = '{model_name}' AND "
                f"params.dataset_name = '{dataset_name}' AND "
                f"params.seed = '{seed}' AND "
                f"params.lr = '{lr}'"
            ),
            order_by=["start_time DESC"] # 맨 앞 부터 start_time이 최신인 순서로 정렬
        ) # PagedList[mlflow.entities.Run], 없으면 빈 PagedList 반환.

        if not runs:
            run_name=f"{model_name}_{dataset_name}_S{seed}_LR{lr}"
            run=self.client.create_run(
                experiment_id=self.experiment_id,
                run_name=run_name
            )
            self.run_id=run.info.run_id
            self.client.log_param(self.run_id,"model_name",model_name)
            self.client.log_param(self.run_id,"dataset_name",dataset_name)
            self.client.log_param(self.run_id,"seed",seed)
            self.client.log_param(self.run_id,"lr",lr)
            print(f"new run {run_name} is created!")
        else:
            run=runs[0]
            self.run_id=run.info.run_id

        # 현재 스레드의 활성 Run으로 설정
        active_run=mlflow.active_run()
        if active_run:
            self.terminate_run()
        mlflow.start_run(run_id=self.run_id)

    def search_run_ids(self,
            model_name:str,
            dataset_name:str,
            seed:int,
            lr:float
        ):
        runs=self.client.search_runs(
            experiment_ids=[self.experiment_id],
            filter_string=(
                f"params.model_name = '{model_name}' AND "
                f"params.dataset_name = '{dataset_name}' AND "
                f"params.seed = '{seed}' AND "
                f"params.lr = '{lr}'"
            ),
            order_by=["start_time DESC"] # 맨 앞 부터 start_time이 최신인 순서로 정렬
        ) # PagedList[mlflow.entities.Run], 없으면 빈 PagedList 반환.
        if not runs:
            return None
        return [run.info.run_id for run in runs]

    def get_run(self,run_id:int):
        try:
            run=self.client.get_run(run_id=run_id)
        except MlflowException as e:
            print(e)
        return run

    def terminate_run(self,status:str|None=None):
        # 현재 활성화된 Run 종료
        try:
            if status is None:
                mlflow.end_run()
            else:
                mlflow.end_run(status=status)
            print(f"current run is terminated!")
        except MlflowException as e:
            print(e)

    def delete_run(self,run_id:str|None=None):
        if run_id is None:
            try:
                self.client.delete_run(self.run_id)
                print(f"current run_id: {self.run_id} is soft-deleted!")
            except MlflowException as e:
                print(f"delete current run_id is failed!")
                print(e)
        else:
            try:
                self.client.delete_run(run_id)
                print(f"run_id: {run_id} is soft-deleted!")
            except MlflowException as e:
                print(f"delete run_id is failed!")
                print(e)

    def save_model(self,
            model:nn.Module,
            artifact_name:str
        ):
        active_run=mlflow.active_run()
        if active_run is not None:
            model_info=mlflow.pytorch.log_model(
                pytorch_model=model,
                name=artifact_name,
                serialization_format="pickle"
            )
            print(f"Complete to save model!")
            print(f"Artifact Name: {artifact_name}")
            print(f"Model ID: {model_info.model_id}")
        else:
            print(f"there are no active run!")

    def search_model_ids(self,
            run_id:str,
            artifact_name:str
        ):
        """
        해당 run의 artifact_name을 가지는 모든 model_ids 반환
        """
        models=self.client.search_logged_models(
            experiment_ids=[self.experiment_id],
            filter_string=(
                f"source_run_id = '{run_id}' AND "
                f"name = '{artifact_name}'"
            ),
            order_by=[
                {"field_name":"creation_time","ascending":False}
            ],
        ) 

        if not models:
            return None
        return [model.model_id for model in models]

    def load_model(self,model_id:str):
        model=mlflow.pytorch.load_model(model_uri=f"models:/{model_id}")
        return model




