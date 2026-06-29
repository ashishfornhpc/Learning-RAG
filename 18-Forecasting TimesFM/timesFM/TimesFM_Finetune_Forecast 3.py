import pandas as pd
import numpy as np
from statsmodels.tsa.seasonal import STL
import snowflake.connector
from snowflake.connector.pandas_tools import write_pandas
import json
import base64
import torch
from torch.utils.data import Dataset
from cryptography.fernet import Fernet
import timesfm
from timesfm import TimesFmCheckpoint, TimesFmHparams, TimesFm
from timesfm.pytorch_patched_decoder import PatchedTimeSeriesDecoder
from huggingface_hub import snapshot_download
from finetuning.finetuning_torch import FinetuningConfig, TimesFMFinetuner
import datetime
from os import path
import os
import matplotlib as mp
os.environ["WANDB_MODE"] = "disabled"

import oracledb
oracledb.init_oracle_client(lib_dir='C:/Users/sbora/Downloads/instantclient-basic-windows.x64-21.13.0.0.0dbru/instantclient_21_13')
connection = oracledb.connect(
  user='xxcf',
  password='ykbYB_TMMB5BOo3unUIP#FAr39YlcZ',
  params=oracledb.ConnectParams(host="129.146.183.141", port=1521, service_name="PDB1.prod.juniperscmcloud.oraclevcn.com")
  )
mycursor = connection.cursor()

def get_config(config_path):
    with open(config_path, 'r') as file:
        config = json.load(file)
    configs = {key: value for key, value in config.items()}
    return configs
    
def load_and_decrypt_secrets(file_path):
    with open(file_path, 'r') as config_file:
        secret = json.load(config_file)
    encrypted_fields = {key: base64.b64decode(value) for key, value in secret.items()}
    cipher = Fernet(encrypted_fields['key'])
    decrypted_fields = {
        key: cipher.decrypt(value).decode() for key, value in encrypted_fields.items() if key != 'key'
    }
    return decrypted_fields

#calling function
config =get_config('C:/Users/sbora/Downloads/config.json')
secret=load_and_decrypt_secrets('C:/Users/sbora/Downloads/encryptedkey.json')
secret['private_key_file']="C:/Users/sbora/Downloads/_SCO_GPO_APP_prod_rsa_key.p8"

def snwflake_connection(role_name,db=config['read_sfdb'],warehouse=config['read_sfwh']):
    ##create snowflake connection 
    ##here for db and warehouse default is read else for write db and warehouse need to be specified
    ctx = snowflake.connector.connect(
        user=secret['sf_user'],
        private_key_file= secret['private_key_file'],
        private_key_file_pwd=secret['private_key_file_pwd'],
        account=secret['sf_account'],
        role=role_name,
        database = db,
        warehouse = warehouse,
        authenticator='snowflake'
        )
    cs = ctx.cursor()
    print("snowflake connection established successfully")
    return ctx,cs

ctx,cs= snwflake_connection(secret['sf_rd_role'])

## Bookings history:
actuals_till = pd.to_datetime('2025-11-01')
mycursor.execute('''
select agile_over_length_part_number || '_' || product_family || '_' || product_line as sku,
       trunc(calculated_requested_ship_date,'month') as crsd,
       sum(booking_quantity) as qty
from ph4_ds_tms_bookings
group by agile_over_length_part_number || '_' || product_family || '_' || product_line, 
       trunc(calculated_requested_ship_date,'month')
''')
ts = pd.DataFrame(mycursor.fetchall(), columns=[desc[0] for desc in mycursor.description] )
ts.columns = ts.columns.str.lower()
ts.crsd = pd.to_datetime(ts.crsd)
ts = ts.sort_values(by=['sku', 'crsd'])

bk_time_stamp = pd.DataFrame()
for j in ts["sku"].unique():
    df = pd.DataFrame()
    dates = pd.date_range(
        ts[ts["sku"] == j]
        .groupby(["sku"], as_index=False)
        .first()["crsd"][0],
        actuals_till,
        freq="MS",
    )
    df["crsd"] = dates
    df["sku"] = j
    bk_time_stamp = pd.concat([bk_time_stamp,df],ignore_index=True)
 
ts = bk_time_stamp.merge(ts,how="left",on=["sku", "crsd"])
ts.fillna(0, inplace=True)
del bk_time_stamp, df, j, dates

## Scoped SKUs:
cs.execute('''
with dates as (
select date_trunc('month',archive_date) as planning_month, max(archive_date) as latest_archival
from  edp_db.edp_view.dm_cloud_xxjn_dem_arch_v
where series_name in ('Final DPOR Ext')
      and archive_date >= add_months(date_trunc('month',sysdate()),-22)
      and archive_date <= add_months(date_trunc('month',sysdate()),-5)
      and archive_timing = 'MONTHLY'
      and date_trunc('month',archive_date)=date_trunc('quarter',archive_date)
group by all
order by 1
)

select distinct date_trunc('month',archive_date) as planning_month,
       product_number_long || '_' || ch_product_family || '_' || ch_product_line as sku
from  edp_db.edp_view.dm_cloud_xxjn_dem_arch_v
where series_name in ('Final DPOR Ext')
      and archive_date in (select latest_archival from dates)
      and archive_timing = 'MONTHLY'
order by 1 desc,2
''')
print("DPOR skus read")
dpor_sku = cs.fetch_pandas_all()
dpor_sku.columns = dpor_sku.columns.str.lower()
dpor_sku.planning_month = pd.to_datetime(dpor_sku.planning_month)
print(dpor_sku.planning_month.unique())

## Filter for dpor skus:
ts['sku_map'] = ts.sku.str.split('_').str[0]
ts = ts[ts.sku.isin(dpor_sku.sku.unique())]

## Create fine tuning dataset:
## Plan month Apr-25
class TimesFM_SKU_Dataset(Dataset):
    def __init__(self, sku_dict, true_context, true_horizon, model_context, model_horizon, freq_type=1):
        self.true_context = true_context          # e.g., 36
        self.true_horizon = true_horizon          # e.g., 6
        self.model_context = model_context        # 128
        self.model_horizon = model_horizon        # 128
        self.freq = freq_type
        self.samples = []

        total = true_context + true_horizon

        for sku, series in sku_dict.items():
            if len(series) < total:
                continue

            for i in range(len(series) - total + 1):
                ctx = series[i:i + true_context]
                fut = series[i + true_context:i + total]
                self.samples.append((sku,ctx, fut))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sku, ctx, fut = self.samples[idx]

        # ---- pad ctx to model_context (left-pad) ----
        ctx_t = torch.zeros(self.model_context, dtype=torch.float32)
        ctx_t[-self.true_context:] = torch.tensor(ctx, dtype=torch.float32)

        # ---- pad fut to model_horizon (right-pad) ----
        fut_t = torch.zeros(self.model_horizon, dtype=torch.float32)
        fut_t[:self.true_horizon] = torch.tensor(fut, dtype=torch.float32)

        padding = torch.zeros_like(ctx_t)
        freq = torch.tensor([self.freq], dtype=torch.int64)

        return ctx_t, padding, freq, fut_t

def get_model(load_weights: bool = False):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    repo_id = "google/timesfm-2.0-500m-pytorch"
    hparams = TimesFmHparams(
        backend=device,
        per_core_batch_size=32,
        horizon_len=128,
        num_layers=50,
        use_positional_embedding=False,
        context_len= 192  # Context length can be anything up to 2048 in multiples of 32                 
    )
    tfm = TimesFm(
        hparams=hparams,
        checkpoint=TimesFmCheckpoint(huggingface_repo_id=repo_id)
        )

    model = PatchedTimeSeriesDecoder(tfm._model_config)
    if load_weights:
        checkpoint_path = path.join(snapshot_download(repo_id), "torch_model.ckpt")
        loaded_checkpoint = torch.load(checkpoint_path, weights_only=True)
        model.load_state_dict(loaded_checkpoint)
    return model, hparams, tfm._model_config 

config = FinetuningConfig(
    batch_size=256,
    num_epochs=10,
    learning_rate=1e-4,
    use_wandb=False,
    freq_type=1,
    log_every_n_steps=10,
    val_check_interval=0.5,
    use_quantile_loss=False
    ) 

## To be used while predicting inside loop
true_context = 36
model_context = 128
true_horizon = 18
padding = torch.zeros(model_context, dtype=torch.float32)
freq = torch.tensor([1], dtype=torch.int64)   # monthly-frequency id
padding = padding.unsqueeze(0) # convert [128] to [1,128]
freq = freq.unsqueeze(0)       # convert [1] to [1,1]

for plan_month in dpor_sku.planning_month.unique():
    ## delete past run model:
    _ = [globals().pop(v) for v in ["finetuner","results","model","hparams","tfm_config"] if v in globals()]
    print(plan_month)

    ts_pm = ts[(ts.crsd<plan_month) & (ts.crsd>=(plan_month - pd.DateOffset(months=48)) )].copy()
    scoped_sku = dpor_sku[dpor_sku.planning_month==plan_month].sku.unique()
    ts_pm = ts_pm[ts_pm.sku.isin(scoped_sku)].copy()

    ## Data Cleaning:
    cleaned = []
    for sku in ts_pm.sku.unique(): #['EX2300-24P_EX_EX2300','EX2300-48P_EX_EX2300']: 
        ts_sku = ts_pm[ts_pm.sku==sku].copy()
        ## Cap outlier residuals at 95th percentile:
        stl = STL(ts_sku['qty'], period=12, robust=True)
        result = stl.fit()
        resid = result.resid
        clean_resid = np.where(resid >= np.percentile(resid,95),np.percentile(resid,95),resid)
        ts_sku.qty = clean_resid + stl.fit().trend + stl.fit().seasonal
        cleaned.append(ts_sku)
    ts_clean = pd.concat(cleaned).reset_index(drop=True)
    print('Data cleaning complete')

    ## Train-test dataset
    train_till = plan_month - pd.DateOffset(months=7)
    ts_pm_train = ts_clean[ts_clean.crsd<= train_till].copy()
    ts_pm_train = ts_pm_train[ts_pm_train.crsd>= (train_till - pd.DateOffset(months=41))].copy()

    ## Extend for 128 train & 128 test:
    sku_dict_train = (ts_pm_train.groupby('sku')['qty'].apply(list).to_dict())
    train_dataset = TimesFM_SKU_Dataset(sku_dict_train,true_context=36,true_horizon=6,model_context=128,model_horizon=128,freq_type=1)

    ## Validation dataset: (to be used for hyperparameter tuning)
    ts_pm_val = ts_clean[ts_clean.crsd< plan_month].copy()
    ts_pm_val = ts_pm_val[ts_pm_val.crsd>= (plan_month - pd.DateOffset(months=42))].copy()
    sku_dict_val = (ts_pm_val.groupby('sku')['qty'].apply(list).to_dict())
    val_dataset = TimesFM_SKU_Dataset(sku_dict_val,true_context=36,true_horizon=6,model_context=128,model_horizon=128,freq_type=1)
    print('Train & validation ready')

    ## Start fine tune:
    model, hparams, tfm_config = get_model(load_weights=True)
    finetuner = TimesFMFinetuner(model, config)
    print("Starting finetuning...",datetime.datetime.now())
    results = finetuner.finetune(train_dataset=train_dataset,val_dataset=val_dataset)
    print()
    print(f"Training complete: {len(results['history']['train_loss'])} epochs at",datetime.datetime.now())
    print()
    print(results['history'])
    
    ## Save epoch information
    write_diagnostics = pd.DataFrame({
        "train_loss": results["history"]["train_loss"],
        "val_loss": results["history"]["val_loss"]
        })
    write_diagnostics.to_csv(f"C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Models/TFM_FT_v3_{plan_month:%Y%m}.csv",index=False)
    
    ## Save model:
    torch.save(finetuner.model.state_dict(), f"C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Models/TFM_FT_v3_{plan_month:%Y%m}.pt")
    print('Model saved in local')

    ## Predictions:
    print('Starting Predictions on future data: ',datetime.datetime.now())
    pred_df = ts[ts.crsd<plan_month][['sku','crsd','qty']]
    pred_df = pred_df[pred_df.crsd>=(plan_month - pd.DateOffset(months=36))]
    pred_df = pred_df[pred_df.sku.isin(scoped_sku)].copy()

    sku_future_forecast = []
    for sku in pred_df.sku.unique(): #[0:5]:
        history = np.array(pred_df[pred_df.sku==sku].qty)[-true_context: ]   ## pick last 36 (or lesser if NPI) points
        ctx_t = torch.zeros(model_context, dtype=torch.float32)
        ctx_t[-len(history):] = torch.tensor(history, dtype=torch.float32)
        ctx_t = ctx_t.unsqueeze(0)   # convert [128] to [1,128]
        with torch.no_grad():
            pred = finetuner.model(ctx_t, padding, freq).cpu().numpy()   # predict using finetuned model
        f1= pred[0][0].mean(axis=1)
        f2= pred[0][1].mean(axis=1)
        f3= pred[0][2].mean(axis=1)
        f4= pred[0][3].mean(axis=1)
        df_future = pd.DataFrame({
            'planning_month': [plan_month]*18,
            'crsd': pd.date_range(start=plan_month, periods=18, freq="MS"),
            'sku': [sku]*18,
            'offset': list(range(18)),
            'f1': pred[0][0].mean(axis=1)[0:18],
            'f2': pred[0][1].mean(axis=1)[0:18],
            'f3': pred[0][2].mean(axis=1)[0:18],
            'f4': pred[0][3].mean(axis=1)[0:18]
            })
        sku_future_forecast.append(df_future)
    all_forecasts = pd.concat(sku_future_forecast).reset_index(drop=True)
    print('Prediction complete!')
    all_forecasts.to_csv(f"C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Data/TFM_FT_v3_{plan_month:%Y%m}.csv",index=False)
    print('Predictions saved in local, continue to next plan cycle')

## Accuracy Calculations:
fcst = pd.concat([
    (
        pd.concat([
            pd.read_csv("C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Data/TFM_FT_v3_202404.csv"),
            pd.read_csv("C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Data/TFM_FT_v3_202407.csv"),
            pd.read_csv("C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Data/TFM_FT_v3_202410.csv"),
            pd.read_csv("C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Data/TFM_FT_v3_202501.csv"),
            pd.read_csv("C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Data/TFM_FT_v3_202504.csv")       
])[['planning_month', 'crsd', 'sku', 'offset', 'f1']].rename(columns={'f1':'forecast'}).assign(flag="f1")
),
(
    pd.concat([
        pd.read_csv("C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Data/TFM_FT_v3_202404.csv"),
        pd.read_csv("C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Data/TFM_FT_v3_202407.csv"),
        pd.read_csv("C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Data/TFM_FT_v3_202410.csv"),
        pd.read_csv("C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Data/TFM_FT_v3_202501.csv"),
        pd.read_csv("C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Data/TFM_FT_v3_202504.csv")
    ])[['planning_month', 'crsd', 'sku', 'offset', 'f2']].rename(columns={'f2':'forecast'}).assign(flag="f2")
),
(
    pd.concat([
        pd.read_csv("C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Data/TFM_FT_v3_202404.csv"),
        pd.read_csv("C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Data/TFM_FT_v3_202407.csv"),
        pd.read_csv("C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Data/TFM_FT_v3_202410.csv"),
        pd.read_csv("C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Data/TFM_FT_v3_202501.csv"),
        pd.read_csv("C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Data/TFM_FT_v3_202504.csv")
    ])[['planning_month', 'crsd', 'sku', 'offset', 'f3']].rename(columns={'f3':'forecast'}).assign(flag="f3")
),
(
    pd.concat([
        pd.read_csv("C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Data/TFM_FT_v3_202404.csv"),
        pd.read_csv("C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Data/TFM_FT_v3_202407.csv"),
        pd.read_csv("C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Data/TFM_FT_v3_202410.csv"),
        pd.read_csv("C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Data/TFM_FT_v3_202501.csv"),
        pd.read_csv("C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Data/TFM_FT_v3_202504.csv")
    ])[['planning_month', 'crsd', 'sku', 'offset', 'f4']].rename(columns={'f4':'forecast'}).assign(flag="f4")
),
(
    pd.concat([
        pd.read_csv("C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Data/TFM_FT_v3_202404.csv"),
        pd.read_csv("C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Data/TFM_FT_v3_202407.csv"),
        pd.read_csv("C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Data/TFM_FT_v3_202410.csv"),
        pd.read_csv("C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Data/TFM_FT_v3_202501.csv"),
        pd.read_csv("C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Data/TFM_FT_v3_202504.csv")
    ]).assign(flag="f_avg").assign(forecast=lambda df: (df['f1'] + df['f2'] + df['f3'] + df['f4']) / 4)[['planning_month', 'crsd', 'sku', 'offset', 'forecast','flag']]
)
])
fcst.head()
fcst.planning_month = pd.to_datetime(fcst.planning_month)
fcst.crsd = pd.to_datetime(fcst.crsd)

fcst1  = pd.read_csv("C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Data/TimesFM1.csv")
fcst1['ds'] = pd.to_datetime(fcst1['ds']) + pd.DateOffset(days=1)
fcst1['planning_month'] = pd.to_datetime(fcst1['planning_month'])
fcst1['offset'] = (
    (fcst1['ds'].dt.year - fcst1['planning_month'].dt.year) * 12
    + (fcst1['ds'].dt.month - fcst1['planning_month'].dt.month)
)
fcst1.offset.unique()
fcst1['flag'] = 'f0'
fcst1 = fcst1[['planning_month','ds','unique_id','offset','timesfm','flag']]
fcst1.columns = fcst.columns
fcst1 = fcst1.merge(fcst[['sku', 'planning_month']].drop_duplicates(),on=['sku', 'planning_month'],how='inner')
fcst1.shape
fcst1.columns

fcst = pd.concat([fcst,fcst1])
fcst.shape
fcst.forecast = np.where(fcst.forecast<0, 0, np.round(fcst.forecast,0))
fcst_linechart = fcst.copy()
fcst.offset = np.floor((fcst.offset/3))*3
fcst.offset.unique()
fcst = fcst.groupby(['flag','planning_month','sku','offset']).agg(forecast = ('forecast','sum'),crsd = ('crsd','min')).reset_index()

## Quarterly Actuals
cs.execute('''
           SELECT product_overlength_part_no || '_' || chw_product_family_text || '_' || chw_product_line_text  as sku,
                  cast(trunc(calculated_requested_ship_date,'quarter') as datetime) as crsd,
                  SUM(ORDER_QUANTITY) as actual
           FROM EDP_DB.EDP_VIEW.BOOKINGS_UNIVERSE_V
           WHERE try_to_number(plant) < 5000
                 and (REASON_FOR_REJECTION = '' OR REASON_FOR_REJECTION IS NULL)
                 and ORDER_TYPE IN ('ZOR','ZDA')
                 and PRODUCT_TYPE NOT IN ('DIEN','HALB','ZALB') 
                 and trunc(calculated_requested_ship_date,'quarter') < trunc(sysdate(),'quarter')
                      GROUP BY all
           ''')
actuals = cs.fetch_pandas_all()
actuals.columns = actuals.columns.str.lower()
actuals = actuals.groupby(["sku","crsd"]).sum().reset_index()

## Cost map:
mycursor.execute('''
                 select ITEM_NAME as SKU,max(FINAL_COST) AS AVG_COGS from SPC.XXJN_GLOBAL_COST_V group by ITEM_NAME
                 ''')
cogs_map = pd.DataFrame(mycursor.fetchall(), columns=[desc[0] for desc in mycursor.description] )
cogs_map.columns = cogs_map.columns.str.lower()

## Join forecasts to actuals
accuracy = fcst.copy()
accuracy.shape
accuracy = pd.merge(accuracy,actuals,on=['sku','crsd'],how='left')
accuracy.actual = accuracy.actual.fillna(0)
accuracy.forecast.sum()
accuracy.actual.sum()

accuracy['sku_map'] = accuracy.sku.str.split('_').str[0]
accuracy = pd.merge(accuracy,cogs_map,left_on='sku_map',right_on='sku',how='left')
accuracy.avg_cogs = accuracy.avg_cogs.fillna(0)

## Calculate errors:
accuracy['ml_cogs'] = accuracy.forecast * accuracy.avg_cogs
accuracy['actual_cogs'] = accuracy.actual * accuracy.avg_cogs
accuracy['abs_err_cogs'] = np.abs(accuracy.ml_cogs - accuracy.actual_cogs)
accuracy['err_cogs'] = accuracy.ml_cogs - accuracy.actual_cogs
accuracy.to_csv("C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Data/TimesFM_Acc.csv",index=False)

op_results = accuracy.groupby(['planning_month','offset','flag']).agg(
    abs_err_cogs = ('abs_err_cogs','sum'),
    actual_cogs = ('actual_cogs','sum')
).reset_index()
op_results['accuracy'] = 1 - (op_results.abs_err_cogs/op_results.actual_cogs)
op_results[op_results.offset==3]

fcst_linechart
cs.execute('''
           SELECT product_overlength_part_no || '_' || chw_product_family_text || '_' || chw_product_line_text  as sku,
                  cast(trunc(calculated_requested_ship_date,'month') as datetime) as crsd,
                  SUM(ORDER_QUANTITY) as actual
           FROM EDP_DB.EDP_VIEW.BOOKINGS_UNIVERSE_V
           WHERE try_to_number(plant) < 5000
                 and (REASON_FOR_REJECTION = '' OR REASON_FOR_REJECTION IS NULL)
                 and ORDER_TYPE IN ('ZOR','ZDA')
                 and PRODUCT_TYPE NOT IN ('DIEN','HALB','ZALB') 
                 and trunc(calculated_requested_ship_date,'month') < trunc(sysdate(),'month')
                 and trunc(calculated_requested_ship_date,'month') >= '2021-01-01'
                      GROUP BY all
           ''')
actuals = cs.fetch_pandas_all()
actuals.columns = actuals.columns.str.lower()
fcst_fill_actuals = actuals.copy()
fcst_fill_actuals['planning_month'] = None
fcst_fill_actuals['offset'] = np.nan
fcst_fill_actuals['flag'] = None
fcst_fill_actuals['forecast'] = np.nan
fcst_linechart['actual'] = np.nan
write_linechart = pd.concat([fcst_linechart,fcst_fill_actuals])
write_linechart.to_csv("C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Data/TimesFM_LinechartData.csv",index=False)



##############################################################################################
## Single month run:
## Train-test-validation split:
plan_month = pd.to_datetime('2025-04-01')
ts_pm = ts[(ts.crsd<plan_month) & (ts.crsd>=(plan_month - pd.DateOffset(months=48)) )]

## Data Cleaning:
cleaned = []
for sku in ts_pm.sku.unique(): #['EX2300-24P_EX_EX2300','EX2300-48P_EX_EX2300']: 
    ts_sku = ts_pm[ts_pm.sku==sku].copy()
    ## Cap outlier residuals at 95th percentile:
    stl = STL(ts_sku['qty'], period=12, robust=True)
    result = stl.fit()
    resid = result.resid
    clean_resid = np.where(resid >= np.percentile(resid,95),np.percentile(resid,95),resid)
    ts_sku.qty = clean_resid + stl.fit().trend + stl.fit().seasonal
    cleaned.append(ts_sku)
ts_clean = pd.concat(cleaned).reset_index(drop=True)



## Train-test dataset
train_till = plan_month - pd.DateOffset(months=7)
ts_pm_train = ts_clean[ts_clean.crsd<= train_till].copy()
ts_pm_train = ts_pm_train[ts_pm_train.crsd>= (train_till - pd.DateOffset(months=41))].copy()
ts_pm_train.crsd.max()
ts_pm_train.crsd.min()

## Extend for 128 train & 128 test:
sku_dict_train = (
    ts_pm_train.groupby('sku')['qty']
      .apply(list)
      .to_dict()
)
sku_dict_train['XFP-10GE-LR_MX Series 3D Universal Edge Routers_Legacy E and M']
train_dataset = TimesFM_SKU_Dataset(
    sku_dict_train,
    true_context=36,
    true_horizon=6,
    model_context=128,
    model_horizon=128,
    freq_type=1
)
len(train_dataset)
train_dataset[1116]

## Validation dataset: (to be used for hyperparameter tuning)
ts_pm_val = ts_clean[ts_clean.crsd< plan_month].copy()
ts_pm_val = ts_pm_val[ts_pm_val.crsd>= (plan_month - pd.DateOffset(months=42))].copy()
ts_pm_val.crsd.max()
ts_pm_val.crsd.min()
sku_dict_val = (
    ts_pm_val.groupby('sku')['qty']
      .apply(list)
      .to_dict()
)
sku_dict_val['XFP-10GE-LR_MX Series 3D Universal Edge Routers_Legacy E and M']
val_dataset = TimesFM_SKU_Dataset(
    sku_dict_val,
    true_context=36,
    true_horizon=6,
    model_context=128,
    model_horizon=128,
    freq_type=1
)
len(val_dataset)
val_dataset[1184][0]

model, hparams, tfm_config = get_model(load_weights=True)
config = FinetuningConfig(
    batch_size=256,
    num_epochs=1,
    learning_rate=1e-4,
    use_wandb=False,
    freq_type=1,
    log_every_n_steps=10,
    val_check_interval=0.5,
    use_quantile_loss=True,
    )

finetuner = TimesFMFinetuner(model, config)

print("\nStarting finetuning...")
results = finetuner.finetune(train_dataset=train_dataset,val_dataset=val_dataset)

print(f"Training history: {len(results['history']['train_loss'])} epochs")
#return finetuner.model, results
print(results['history'])
## Save model:
torch.save(finetuner.model.state_dict(), "C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Models/TimesFM_Finetuned_v3.pt")
print(datetime.datetime.now())
## 50 layers, 5 epochs:
# {'train_loss': [641061.931640625, 14760.27412109375, 12743.60185546875, 11440.0142578125, 11040.35166015625], 
# 'val_loss': [17794.772216796875, 16865.29912109375, 16243.103076171876, 15342.417529296876, 14306.845166015624], 
# 'learning_rate': [0.0001, 0.0001, 0.0001, 0.0001, 0.0001]}


## Read model:
model_finetuned, _, _ = get_model(load_weights=False)
model_finetuned.load_state_dict(torch.load("C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Models/TimesFM_Finetuned_v3.pt"))
model_finetuned.eval()

#np.set_printoptions(threshold=np.inf)
#####################################################################################
## Fixed settings
true_context = 36
model_context = 128
true_horizon = 18
padding = torch.zeros(model_context, dtype=torch.float32)
freq = torch.tensor([1], dtype=torch.int64)   # monthly-frequency id
padding = padding.unsqueeze(0) # convert [128] to [1,128]
freq = freq.unsqueeze(0)       # convert [1] to [1,1]

plan_month
pred_df = ts[ts.crsd<plan_month][['sku','crsd','qty']]
pred_df = pred_df[pred_df.crsd>=(plan_month - pd.DateOffset(months=36))]
pred_df.crsd.max()
pred_df.crsd.min()

sku_future_forecast = []
for sku in pred_df.sku.unique(): #[0:5]:
    print(sku)
    history = np.array(pred_df[pred_df.sku==sku].qty)[-true_context: ]   ## pick last 36 (or lesser if NPI) points
    ctx_t = torch.zeros(model_context, dtype=torch.float32)
    ctx_t[-len(history):] = torch.tensor(history, dtype=torch.float32)
    ctx_t = ctx_t.unsqueeze(0)   # convert [128] to [1,128]
    with torch.no_grad():
        pred = model_finetuned(ctx_t, padding, freq).detach().cpu().numpy()   # predict using finetuned model
        f1= pred[0][0].mean(axis=1)
        f2= pred[0][1].mean(axis=1)
        f3= pred[0][2].mean(axis=1)
        f4= pred[0][3].mean(axis=1)
        df_future = pd.DataFrame({
            'planning_month': [plan_month]*18,
            'crsd': pd.date_range(start=plan_month, periods=18, freq="MS"),
            'sku': [sku]*18,
            'offset': list(range(18)),
            'f1': pred[0][0].mean(axis=1)[0:18],
            'f2': pred[0][1].mean(axis=1)[0:18],
            'f3': pred[0][2].mean(axis=1)[0:18],
            'f4': pred[0][3].mean(axis=1)[0:18]
            })
        sku_future_forecast.append(df_future)
all_forecasts = pd.concat(sku_future_forecast).reset_index(drop=True)

all_forecasts_backup = all_forecasts.copy()
all_forecasts_backup.to_csv('C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Data/TFM_FT_v3_2025-04-01.csv',index=False)


import os, contextlib
from io import StringIO

sku_future_forecast = []
for plan_month in dpor_sku.planning_month.unique():
    print(plan_month)
    ts_pm = ts[ts.crsd< plan_month].copy()
    ts_pm = ts_pm[ts_pm.crsd>= (plan_month-pd.DateOffset(months=36))].copy()
    ts_pm = ts_pm[ts_pm.sku.isin(dpor_sku[dpor_sku.planning_month==plan_month].sku)]

    ts_pm_clean = []
    for sku in ts_pm.sku.unique(): #['EX2300-24P_EX_EX2300','EX2300-48P_EX_EX2300']:
        ts_sku = ts_pm[ts_pm.sku==sku].copy()

        ## Cap outlier residuals at 95th percentile:
        stl = STL(ts_sku['qty'], period=12, robust=True)
        result = stl.fit()
        resid = result.resid
        clean_resid = np.where(resid >= np.percentile(resid,95),np.percentile(resid,95),resid)
        ts_sku.qty = clean_resid + stl.fit().trend + stl.fit().seasonal

        ts_pm_clean.append(ts_sku)

    print('Clean up done, now start predictions')
    input_df = pd.concat(ts_pm_clean).reset_index(drop=True) 
    input_df = input_df[['sku','crsd','qty']]
    input_df.columns = ['unique_id','ds','y']
    with contextlib.redirect_stdout(open(os.devnull, "w")):
        future_df = tfm.forecast_on_df(
            inputs=input_df,
            freq="ME",
            value_name="y",
            num_jobs=1
            )  
    future_df['planning_month'] = plan_month
    sku_future_forecast.append(future_df) 

print(datetime.datetime.now())
all_forecasts = pd.concat(sku_future_forecast).reset_index(drop=True)
all_forecasts.to_csv("C:/Users/sbora/Desktop/TimesFM1.csv")
all_forecasts.forecast.isna().max()
all_forecasts.columns
all_forecasts.planning_month.value_counts()
all_forecasts = all_forecasts[['planning_month','unique_id','ds','timesfm']]
all_forecasts.columns = ['planning_month','sku','crsd','forecast']
all_forecasts.crsd.unique()
all_forecasts.crsd = all_forecasts.crsd + pd.DateOffset(days=1)

all_forecasts["offset"] = (all_forecasts.crsd.dt.to_period("M") - all_forecasts.planning_month.dt.to_period("M")).apply(lambda x: x.n)
all_forecasts.offset.value_counts()

## Calculate accuracies:
## Quarterly Actuals
cs.execute('''
           SELECT product_overlength_part_no || '_' || chw_product_family_text || '_' || chw_product_line_text  as sku,
                  cast(trunc(calculated_requested_ship_date,'quarter') as datetime) as crsd,
                  SUM(ORDER_QUANTITY) as actual
           FROM EDP_DB.EDP_VIEW.BOOKINGS_UNIVERSE_V
           WHERE try_to_number(plant) < 5000
                 and (REASON_FOR_REJECTION = '' OR REASON_FOR_REJECTION IS NULL)
                 and ORDER_TYPE IN ('ZOR','ZDA')
                 and PRODUCT_TYPE NOT IN ('DIEN','HALB','ZALB') 
                 and trunc(calculated_requested_ship_date,'quarter') < trunc(sysdate(),'quarter')
                      GROUP BY all
           ''')
actuals = cs.fetch_pandas_all()
actuals.columns = actuals.columns.str.lower()
actuals = actuals.groupby(["sku","crsd"]).sum().reset_index()

## Cost map:
mycursor.execute('''
                 select ITEM_NAME as SKU,max(FINAL_COST) AS AVG_COGS from SPC.XXJN_GLOBAL_COST_V group by ITEM_NAME
                 ''')
cogs_map = pd.DataFrame(mycursor.fetchall(), columns=[desc[0] for desc in mycursor.description] )
cogs_map.columns = cogs_map.columns.str.lower()

## Join forecasts to actuals
accuracy = all_forecasts.copy()
accuracy.crsd = accuracy.crsd.dt.to_period('Q').dt.start_time
accuracy['forecast'] = accuracy.f4
accuracy = accuracy.groupby(['planning_month','sku','crsd']).agg(forecast = ('forecast','sum'),offset = ('offset','min')).reset_index()
accuracy.shape
accuracy = pd.merge(accuracy,actuals,on=['sku','crsd'],how='left')
accuracy.actual = accuracy.actual.fillna(0)
accuracy.actual = np.where(accuracy.actual<0, 0, accuracy.actual)
accuracy.forecast = np.where(accuracy.forecast<0, 0, accuracy.forecast)
accuracy.forecast.sum()
accuracy.actual.sum()

accuracy['sku_map'] = accuracy.sku.str.split('_').str[0]
accuracy = pd.merge(accuracy,cogs_map,left_on='sku_map',right_on='sku',how='left')
accuracy.avg_cogs = accuracy.avg_cogs.fillna(0)

## Calculate errors:
accuracy['ml_cogs'] = accuracy.forecast * accuracy.avg_cogs
accuracy['actual_cogs'] = accuracy.actual * accuracy.avg_cogs
accuracy['abs_err_cogs'] = np.abs(accuracy.ml_cogs - accuracy.actual_cogs)
accuracy['err_cogs'] = accuracy.ml_cogs - accuracy.actual_cogs

result = accuracy.groupby(['planning_month','offset']).agg(
    abs_err_cogs = ('abs_err_cogs','sum'),
    actual_cogs = ('actual_cogs','sum')
).reset_index()
result['accuracy'] = 1 - (result.abs_err_cogs/result.actual_cogs)
result[result.offset==3]










import chronos
import inspect
from chronos import ChronosPipeline

print("Chronos version:", chronos.__version__)
print("\nChronosPipeline methods:")
print([m for m in dir(ChronosPipeline) if not m.startswith("_")])

print("\nFull signature of predict():")
print(inspect.signature(ChronosPipeline.predict))

print("\nFull signature of any fit() method if present:")
print([m for m in dir(ChronosPipeline) if "fit" in m.lower()])


