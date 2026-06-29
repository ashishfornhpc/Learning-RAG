import pandas as pd
import numpy as np
from statsmodels.tsa.seasonal import STL
import snowflake.connector
from snowflake.connector.pandas_tools import write_pandas
import json
import base64
import torch
from cryptography.fernet import Fernet
import timesfm
import datetime


# import oracledb
# oracledb.init_oracle_client(lib_dir='C:/Users/agoel/OneDrive - Juniper Networks, Inc/Documents/Drivers/ojdbc7jar/instantclient_21_13')
# connection = oracledb.connect(
#   user='xxcf',
#   password='ykbYB_TMMB5BOo3unUIP#FAr39YlcZ',
#   params=oracledb.ConnectParams(host="129.146.183.141", port=1521, service_name="PDB1.prod.juniperscmcloud.oraclevcn.com")
#   )
# mycursor = connection.cursor()


def get_config(config_path):
    # Load the config JSON configuration
    with open(config_path, 'r') as file:
        config = json.load(file)

    # Extract keys that match common secret terms
    configs = {key: value for key, value in config.items()}

    return configs
    
def load_and_decrypt_secrets(file_path):
    #load and decrypt secrets from encrypted.json file
    with open(file_path, 'r') as config_file:
        secret = json.load(config_file)

    # Decode base64 encoded values
    encrypted_fields = {key: base64.b64decode(value) for key, value in secret.items()}

    # Initialize Fernet cipher with the decoded key
    cipher = Fernet(encrypted_fields['key'])

    # Decrypt all fields except for 'key'
    decrypted_fields = {
        key: cipher.decrypt(value).decode() for key, value in encrypted_fields.items() if key != 'key'
    }
    
    # Return the decrypted secrets
    return decrypted_fields

# #calling function
# config =get_config('C:/Users/sbora/Downloads/config.json')
# secret=load_and_decrypt_secrets('C:/Users/sbora/Downloads/encryptedkey.json')
# secret['private_key_file']="C:/Users/sbora/Downloads/_SCO_GPO_APP_prod_rsa_key.p8"

#for local run
config =get_config('C:/Users/agoel/OneDrive - Juniper Networks, Inc/Documents/Projects/5 Adhoc_Analysis/JNP_portfolio_trns_fr_ken/config.json')
secret=load_and_decrypt_secrets('C:/Users/agoel/OneDrive - Juniper Networks, Inc/Documents/Projects/5 Adhoc_Analysis/JNP_portfolio_trns_fr_ken/encryptedkey.json')
secret['private_key_file']="C:/Users/agoel/OneDrive - Juniper Networks, Inc/Documents/Projects/5 Adhoc_Analysis/JNP_portfolio_trns_fr_ken/_SCO_GPO_APP_prod_rsa_key.p8"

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
cs.execute('''
SELECT product_overlength_part_no || '_' || chw_product_family_text || '_' || chw_product_line_text  as sku,
                  cast(trunc(calculated_requested_ship_date,'month') as datetime) as crsd,
                  SUM(ORDER_QUANTITY) as qty
           FROM EDP_DB.EDP_VIEW.BOOKINGS_UNIVERSE_V
           WHERE try_to_number(plant) < 5000
                 and (REASON_FOR_REJECTION = '' OR REASON_FOR_REJECTION IS NULL)
                 and ORDER_TYPE IN ('ZOR','ZDA')
                 and PRODUCT_TYPE NOT IN ('DIEN','HALB','ZALB') 
                 and trunc(calculated_requested_ship_date,'month') < trunc(sysdate(),'month')
                AND product_overlength_part_no in ('EX2300-24P','EX2300-48P','EX4100-48MP')
                      GROUP BY all
''')
ts = cs.fetch_pandas_all()
ts.columns = ts.columns.str.lower()
ts.crsd = pd.to_datetime(ts.crsd,format="%Y-%m-%d")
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
      and archive_date >= add_months(date_trunc('month',sysdate()),-24)
      and archive_date <= add_months(date_trunc('month',sysdate()),-5)
      and archive_timing = 'MONTHLY'
      and date_trunc('month',archive_date)=date_trunc('quarter',archive_date)
group by all
order by 1
)

select distinct date_trunc('month',archive_date) as planning_month,
       product_number_long as sku
from  edp_db.edp_view.dm_cloud_xxjn_dem_arch_v
where series_name in ('Final DPOR Ext')
      and archive_date in (select latest_archival from dates)
      and archive_timing = 'MONTHLY'
           AND product_number_long in ('EX2300-24P','EX2300-48P','EX4100-48MP')
order by 1 desc,2
''')
print("DPOR skus read")
dpor_sku = cs.fetch_pandas_all()
dpor_sku.columns = dpor_sku.columns.str.lower()
dpor_sku.planning_month = pd.to_datetime(dpor_sku.planning_month)
print(dpor_sku.planning_month.unique())

## Filter for dpor skus:
ts['sku_map'] = ts.sku.str.split('_').str[0]
ts = ts[ts.sku_map.isin(dpor_sku.sku.unique())]

ts.to_csv('C:/Users/agoel/Downloads/ts.csv',index=False)

# tfm = timesfm.TimesFm(
#       hparams=timesfm.TimesFmHparams(
#           backend="cpu",
#           per_core_batch_size=32,
#           horizon_len=18,
#           use_positional_embedding=False,
#           context_len=36,
#       ),
#       checkpoint=timesfm.TimesFmCheckpoint(
#           huggingface_repo_id="google/timesfm-2.0-500m-pytorch"),
#   )

# import timesfm

# tfm = timesfm.TimesFm(hparams=timesfm.TimesFmHparams(backend='cpu',context_len=36,horizon_len=18,),checkpoint=timesfm.TimesFmCheckpoint(huggingface_repo_id='google/timesfm-2.0-500m-pytorch'));print('Loaded OK');


tfm = timesfm.TimesFm(
    hparams=timesfm.TimesFmHparams(
        backend="cpu",           
        per_core_batch_size=32,
        horizon_len=18,
        # output_patch_len=16
    ),
    checkpoint=timesfm.TimesFmCheckpoint(
        huggingface_repo_id="google/timesfm-1.0-200m-pytorch"
    )
)

# point_forecast, experimental_quantile_forecast = tfm.forecast(
#     [np.sin(np.linspace(0, 20, 100))],
#     freq=[2]
# )[0]

torch.manual_seed(42)

import os, contextlib
from io import StringIO

# function to see STL decomposition
import matplotlib.pyplot as plt

def stl_plot(stl_fit_object):
    # Create a 2x2 grid for the subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
    stl_fit_object.observed.plot(ax=ax1, color='darkgreen')
    ax1.set_ylabel('Observed')
    stl_fit_object.trend.plot(ax=ax2, color='darkgreen')
    ax2.set_ylabel('Trend')
    stl_fit_object.seasonal.plot(ax=ax3, color='darkgreen')
    ax3.set_ylabel('Seasonal')
    stl_fit_object.resid.plot(ax=ax4, color='darkgreen')
    ax4.set_ylabel('Residual')
    plt.tight_layout()
    plt.show()
    return None

sku_future_forecast = []
for plan_month in dpor_sku.planning_month.unique():
    print(plan_month)
    ts_pm = ts[ts.crsd< plan_month].copy()
    ts_pm = ts_pm[ts_pm.crsd>= (plan_month-pd.DateOffset(months=36))].copy()
    ts_pm = ts_pm[ts_pm.sku_map.isin(dpor_sku[dpor_sku.planning_month==plan_month].sku)]

    ts_pm_clean = []
    for sku in ts_pm.sku.unique(): #['EX2300-24P_EX_EX2300','EX2300-48P_EX_EX2300']:
        ts_sku = ts_pm[ts_pm.sku==sku].copy()

        ## Cap outlier residuals at 95th percentile:
        stl = STL(ts_sku['qty'], period=12,  robust=True) #trend=15, seasonal=3
        result = stl.fit()
        stl_plot(stl_fit_object=result)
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
all_forecasts.to_csv("C:/Users/agoel/Downloads//TimesFM2.csv")
all_forecasts.timesfm.isna().sum()
all_forecasts.columns
all_forecasts.planning_month.value_counts()
all_forecasts = all_forecasts[['planning_month','unique_id','ds','timesfm']]
all_forecasts.columns = ['planning_month','sku','crsd','forecast']
all_forecasts.crsd.unique()
all_forecasts.crsd = all_forecasts.crsd + pd.DateOffset(days=1)
all_forecasts.forecast = np.where(all_forecasts.forecast<0,0,np.round(all_forecasts.forecast,0))

sku1 = "EX4100-48MP"
all_forecasts[(all_forecasts.planning_month==pd.to_datetime('2024-04-01')) & (all_forecasts.sku.str.startswith("EX4100-48MP"))]
ts[ts.sku.str.startswith("EX4100-48MP")]

all_forecasts["offset"] = (all_forecasts.crsd.dt.to_period("M") - all_forecasts.planning_month.dt.to_period("M")).apply(lambda x: x.n)
all_forecasts.offset.value_counts()

# first_bk = ts.groupby('sku')['crsd'].min().reset_index()
# first_bk.to_csv('C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Data/QC/EDP_startdate.csv',index=False)

# mycursor.execute('''
# select agile_over_length_part_number || '_' || product_family || '_' || product_line as sku,
#        trunc(calculated_requested_ship_date,'month') as crsd,
#        sum(booking_quantity) as qty
# from ph4_ds_tms_bookings
# group by agile_over_length_part_number || '_' || product_family || '_' || product_line, 
#        trunc(calculated_requested_ship_date,'month')
# ''')
# ts = pd.DataFrame(mycursor.fetchall(), columns=[desc[0] for desc in mycursor.description] )
# first_ph4 = ts.groupby('SKU')['CRSD'].min().reset_index()
# first_ph4.to_csv('C:/Users/sbora/Desktop/Projects/Demand Sensing/Gen5/Data/QC/Oracle_startdate.csv',index=False)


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
                 AND product_overlength_part_no in ('EX2300-24P','EX2300-48P','EX4100-48MP')
                      GROUP BY all
           ''')
actuals = cs.fetch_pandas_all()
actuals.columns = actuals.columns.str.lower()
actuals = actuals.groupby(["sku","crsd"]).sum().reset_index()

## Join forecasts to actuals
accuracy = all_forecasts.copy()
accuracy.crsd = accuracy.crsd.dt.to_period('Q').dt.start_time
accuracy = accuracy.groupby(['planning_month','sku','crsd']).agg(forecast = ('forecast','sum'),offset = ('offset','min')).reset_index()
accuracy.shape
accuracy = pd.merge(accuracy,actuals,on=['sku','crsd'],how='left')
accuracy.actual = accuracy.actual.fillna(0)
accuracy.forecast.sum()
accuracy.actual.sum()

## Cost map:
mycursor.execute('''
                 select ITEM_NAME as SKU,max(FINAL_COST) AS AVG_COGS from SPC.XXJN_GLOBAL_COST_V 
                 where item_name in  ('EX2300-24P','EX2300-48P','EX4100-48MP')
                 group by ITEM_NAME
                 ''')
cogs_map = pd.DataFrame(mycursor.fetchall(), columns=[desc[0] for desc in mycursor.description] )
cogs_map.columns = cogs_map.columns.str.lower()

accuracy['sku_map'] = accuracy.sku.str.split('_').str[0]
accuracy = pd.merge(accuracy,cogs_map,left_on='sku_map',right_on='sku',how='left')
accuracy.avg_cogs = accuracy.avg_cogs.fillna(0)

## Calculate errors:
accuracy['ml_cogs'] = accuracy.forecast * accuracy.avg_cogs
accuracy['actual_cogs'] = accuracy.actual * accuracy.avg_cogs
accuracy['abs_err_cogs'] = np.abs(accuracy.ml_cogs - accuracy.actual_cogs)
accuracy['err_cogs'] = accuracy.ml_cogs - accuracy.actual_cogs

results = accuracy.groupby(['planning_month','offset']).agg(
    abs_err_cogs = ('abs_err_cogs','sum'),
    actual_cogs = ('actual_cogs','sum')
).reset_index()
results['accuracy'] = 1 - (results.abs_err_cogs/results.actual_cogs)
results[results.offset==3]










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


