import joblib
import dagshub
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path
import datetime as dt
from sklearn.pipeline import Pipeline
from sklearn import set_config
from time import sleep
from yaml import safe_load


set_config(transform_output="pandas")
root_path = Path(__file__).resolve().parent
with open(root_path / "params.yaml") as file:
       tracking = safe_load(file)["tracking"]


@st.cache_resource
def load_registry_models(repo_owner, repo_name, model_name):
       dagshub.init(repo_owner=repo_owner, repo_name=repo_name, mlflow=True)
       tracking_uri = f"https://dagshub.com/{repo_owner}/{repo_name}.mlflow"
       mlflow.set_tracking_uri(tracking_uri)
       mlflow.set_registry_uri(tracking_uri)
       client = mlflow.MlflowClient()
       versions = client.get_latest_versions(name=model_name, stages=["Production"])
       if not versions:
              raise ValueError("No Production model found. Finish the DVC pipeline, "
                               "then run promote_model.py after reviewing validation results.")
       version = versions[0]
       # Pin the version so the model and preprocessing always come from the same run.
       model = mlflow.sklearn.load_model(f"models:/{model_name}/{version.version}")
       preprocessing = []
       for filename in ["encoder.joblib", "scaler.joblib", "mb_kmeans.joblib"]:
              path = mlflow.artifacts.download_artifacts(
                     artifact_uri=f"runs:/{version.run_id}/{filename}")
              preprocessing.append(joblib.load(path))
       return model, *preprocessing, version.version


try:
       model, encoder, scaler, kmeans, model_version = load_registry_models(
              tracking["repo_owner"], tracking["repo_name"], tracking["model_name"])
except Exception as error:
       st.error(f"Could not load your Production model: {error}")
       st.stop()

st.caption(f"Registry: {tracking['repo_owner']}/{tracking['repo_name']} | "
           f"Production model version: {model_version}")

# Clear the model cache after promoting a new Production version.
if st.sidebar.button("Reload Production model"):
       load_registry_models.clear()
       st.rerun()

# Historical features used for the March replay dashboard.
data_path = root_path / "data/processed/test.csv"
df = pd.read_csv(data_path, parse_dates=["tpep_pickup_datetime"])
df = df.set_index("tpep_pickup_datetime")

# Assign map points using the registered clustering model, not old region IDs.
plot_data_path = root_path / "data/external/plot_data.csv"
if plot_data_path.exists():
       df_plot = pd.read_csv(plot_data_path)
       df_plot = df_plot[["pickup_latitude", "pickup_longitude"]].dropna().copy()
else:
       lookup = pd.read_csv(root_path / "data/external/taxi_zone_region_lookup.csv")
       df_plot = lookup.rename(columns={"centroid_lat": "pickup_latitude",
                                        "centroid_lon": "pickup_longitude"})
       df_plot = df_plot.loc[
              df_plot["pickup_latitude"].between(40.60, 40.85)
              & df_plot["pickup_longitude"].between(-74.05, -73.70),
              ["pickup_latitude", "pickup_longitude"]].copy()

coordinate_columns = ["pickup_latitude", "pickup_longitude"]
scaled_points = scaler.transform(df_plot[coordinate_columns])
df_plot["region"] = kmeans.predict(scaled_points)


# UI of app
# make the title for the page
st.title("Uber Demand in New York City 🚕🌆")

# select for only neighbors or all
st.sidebar.title("Options")
map_type = st.sidebar.radio(label="Select the type of Map",
                     options=["Complete NYC Map", "Only for Neighborhood Regions"],
                     index=1)

# select the date
st.subheader("Date")
date = st.date_input("Select the date", value=None,
                     min_value=dt.date(year=2016, month=3, day=1),
                     max_value=dt.date(year=2016, month=3, day=31)) 
st.write("**Date:**", date)

# select the time of day
st.subheader("Time")
time = st.time_input("Select the time", value=None)
st.write("**Current Time:**", time)

if date and time:

       # next time interval
       delta = dt.timedelta(minutes=15)
       next_interval = dt.datetime(year=date.year,
                                   month=date.month,
                                   day=date.day, 
                                   hour=time.hour, 
                                   minute=time.minute) + delta
       st.write("Demand for Time: ", next_interval.time())

       # create the datetime index
       index = pd.Timestamp(next_interval)
       if index not in df.index:
              st.warning("Choose an available 15-minute interval in March 2016.")
              st.stop()
       st.write("**Date & Time:**", index)
       
       # sample a latitude longitude value
       st.subheader("Location")
       sample_loc = df_plot.sample(1).reset_index(drop=True)
       lat = sample_loc["pickup_latitude"].item()
       long = sample_loc["pickup_longitude"].item()
       region = sample_loc["region"].item()
       st.write("**Sample location for this historical replay**")
       st.write(f"Lat: {lat}")
       st.write(f"Long: {long}")
       
       with st.spinner("Fetching your Current Region"):
              sleep(3)
              
       st.write("Region ID: ", region)
       # scale the data
       scaled_cord = scaler.transform(sample_loc[coordinate_columns])
       
       # plot the map
       st.subheader("MAP")
       
       # list of 30 hex colors on a white background with 8 digits
       colors = ["#FF0000", "#FF4500", "#FF8C00", "#FFD700", "#ADFF2F", 
              "#32CD32", "#008000", "#006400", "#00FF00", "#7CFC00", 
              "#00FA9A", "#00FFFF", "#40E0D0", "#4682B4", "#1E90FF", 
              "#0000FF", "#0000CD", "#8A2BE2", "#9932CC", "#BA55D3", 
              "#FF00FF", "#FF1493", "#C71585", "#FF4500", "#FF6347", 
              "#FFA07A", "#FFDAB9", "#FFE4B5", "#F5DEB3", "#EEE8AA"]

       # add color to the data
       region_colors = {region_id: colors[region_id] for region_id in range(len(colors))}
       df_plot["color"] = df_plot["region"].map(region_colors)
       
       # make prediction pipeline
       pipe = Pipeline([
              ('encoder',encoder),
              ('reg',model)
       ])
       


       if map_type == "Complete NYC Map":
              # progress bar
              progress_bar = st.progress(value=0,text="Operation in progress. Please wait.")
              for percent_complete in range(100):
                     sleep(0.05)
                     progress_bar.progress(percent_complete + 1, text="Operation in progress. Please wait.")
              
              # map
              st.map(data=df_plot, latitude="pickup_latitude", 
                     longitude="pickup_longitude", size=0.01,
                     color="color")
              
              # remove the progress bar
              progress_bar.empty()
              
              # filter the data 
              input_data = df.loc[index, :].sort_values("region")
              target = input_data["total_pickups"]

              # do the predictions
              predictions = np.maximum(0, pipe.predict(input_data.drop(columns=["total_pickups"])))
              
              # show the map labels
              # Display the map legend
              st.markdown("### Map Legend")
              for position, ind in enumerate(input_data["region"].astype(int)):
                     color = colors[ind]
                     demand = predictions[position]
                     if region == ind:
                            region_id = f"{ind} (Current region)"
                     else:
                            region_id = ind
                     st.markdown(
                     f'<div style="display: flex; align-items: center;">'
                     f'<div style="background-color:{color}; width: 20px; height: 10px; margin-right: 10px;"></div>'
                     f'Region ID: {region_id} <br>'
                     f"Demand: {int(demand)} <br> <br>", unsafe_allow_html=True
                     )
              
       elif map_type == "Only for Neighborhood Regions":
              
              # calculate the distances from centroid
              distances = np.asarray(kmeans.transform(scaled_cord)).ravel().tolist()
              distances = list(enumerate(distances))
              sorted_distances = sorted(distances, key=lambda x: x[1])[0:9]
              indexes = sorted([ind[0] for ind in sorted_distances])
              
              # filter plot data on regions
              df_plot_filtered = df_plot[df_plot["region"].isin(indexes)]
              
              # progress bar
              progress_bar = st.progress(value=0,text="Operation in progress. Please wait.")
              for percent_complete in range(100):
                     sleep(0.05)
                     progress_bar.progress(percent_complete + 1, text="Operation in progress. Please wait.")
              
              # map
              st.map(data=df_plot_filtered, latitude="pickup_latitude", 
                     longitude="pickup_longitude", size=0.01,
                     color="color")
              
              # remove the progress bar
              progress_bar.empty()
              
              # filter the data 
              input_data = df.loc[index, :]
              input_data = input_data.loc[input_data["region"].isin(indexes), :].sort_values("region")
              target = input_data["total_pickups"]

              # do the predictions
              predictions = np.maximum(0, pipe.predict(input_data.drop(columns=["total_pickups"])))
              
              # show the map labels
              # Display the map legend
              st.markdown("### Map Legend")
              for position, ind in enumerate(input_data["region"].astype(int)):
                     color = colors[ind]
                     demand = predictions[position]
                     if region == ind:
                            region_id = f"{ind} (Sample region)"
                     else:
                            region_id = ind
                     st.markdown(
                     f'<div style="display: flex; align-items: center;">'
                     f'<div style="background-color:{color}; width: 20px; height: 10px; margin-right: 10px;"></div>'
                     f'Region ID: {region_id} <br>'
                     f"Demand: {int(demand)} <br> <br>", unsafe_allow_html=True
              )
       
       
       
       
       

       

