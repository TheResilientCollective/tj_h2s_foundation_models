# this was the downloaded code from the TabPFM console test. A file was uploaded.

# thiking was enabled.
# pip install tabpfn-client==0.11.2 pandas scikit-learn openpyxl xlrd
import os
import pandas as pd
from sklearn.model_selection import train_test_split
os.environ["TABPFN_CLIENT_API_URL"] = "https://api.priorlabs.ai"
from tabpfn_client import TabPFNClassifier, set_access_token

API_KEY = "tabpfn_sk_45mP_qKNligtn-OOBlTSfX5_GQNikPfMQjEJgvfe4Ok"
set_access_token(API_KEY)

def load_data(path, limit):
    if path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path, keep_default_na=False, na_values=[""]).dropna(how="all").head(limit)
    frame = pd.read_csv(path, sep=None, engine="python", keep_default_na=False, na_values=[""])
    frame.columns = frame.columns.astype(str).str.strip()
    return frame.head(limit)

data = load_data("h2s_exceedance_model_data_5ppb.csv", 23644)
features = ["index","time","site_name","H2S","temperature_2m","wind_speed_10m","wind_direction_10m","wind_gusts_10m","precipitation","relative_humidity_2m","surface_pressure","cloud_cover","dewpoint_2m","wind_direction_categorical","wind_direction_sin","wind_direction_cos","wind_speed_10m_avg_2h","wind_speed_10m_avg_3h","wind_speed_10m_avg_4h","wind_gusts_10m_max_2h","wind_gusts_10m_max_3h","wind_gusts_10m_max_4h","wind_direction_sin_lag_6h","wind_direction_sin_lag_9h","wind_direction_cos_lag_6h","wind_direction_cos_lag_9h","wind_temp_interaction","humidity_temp_interaction","wind_direction_categorical_encoded","Flow (m^3/s)--Border","tide_height","tidal_state","tidal_state_encoded","sbiwtp_flow_mgd","sbiwtp_anomaly","sbiwtp_deficit","sbiwtp_flow_x_temp","sbiwtp_hourly_mgd","sbiwtp_sli","sbiwtp_influent_mgd","sbiwtp_net_mgd","sbiwtp_capacity_mgd","sbiwtp_over_capacity","border_flow_mgd","border_minus_effluent_mgd","border_over_effluent","day_night","hour_sin","hour_cos","month_sin","month_cos","is_night","source_regime","flow_log","flow_low","flow_high","stable_atm","h2s_lag_1h","h2s_lag_3h","h2s_lag_6h","h2s_rolling_6h","h2s_rolling_24h","flow_lag_6h","flow_rolling_24h","h2s_measured","datetime","hour","date","period","exceedance_threshold"]
target = "h2s_risk"
has_target = data[target].notna() & ~data[target].astype(str).str.strip().str.lower().isin(["", "nan"])
labelled = data.loc[has_target]
X = labelled[features]
y = labelled[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = TabPFNClassifier(
    model_path="v3.5_default",
    thinking_mode=True,
    thinking_effort="mini",
)
model.fit(X_train, y_train)
output = X_test.copy()
output[target] = y_test
output["prediction"] = model.predict(X_test)
output.to_csv("predictions.csv", index=False)
print(output)
