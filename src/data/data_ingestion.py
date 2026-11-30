from pathlib import Path
import logging

import pandas as pd
import pyarrow.parquet as pq


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("data_ingestion")


def read_clean_batches(data_path, zone_lookup, month_start, month_end):
    # These Parquet files contain taxi-zone IDs, not original GPS coordinates.
    # Use the zone centroids as approximate pickup and drop-off locations.
    columns = ["tpep_pickup_datetime", "PULocationID", "DOLocationID",
               "trip_distance", "fare_amount"]
    with pq.ParquetFile(data_path) as parquet:
        for batch in parquet.iter_batches(batch_size=250000, columns=columns):
            df = batch.to_pandas()
            df["tpep_pickup_datetime"] = pd.to_datetime(df["tpep_pickup_datetime"], errors="coerce")

            # Discard timestamps outside this file's intended month.
            df = df.loc[(df["tpep_pickup_datetime"] >= month_start) &
                        (df["tpep_pickup_datetime"] < month_end)].copy()

            df["pickup_latitude"] = df["PULocationID"].map(zone_lookup["centroid_lat"])
            df["pickup_longitude"] = df["PULocationID"].map(zone_lookup["centroid_lon"])
            df["dropoff_latitude"] = df["DOLocationID"].map(zone_lookup["centroid_lat"])
            df["dropoff_longitude"] = df["DOLocationID"].map(zone_lookup["centroid_lon"])

            # Keep the existing geographic, fare and distance filters.
            # Unknown zone IDs map to missing coordinates and are excluded here.
            valid = (
                df["pickup_latitude"].between(40.60, 40.85)
                & df["pickup_longitude"].between(-74.05, -73.70)
                & df["dropoff_latitude"].between(40.60, 40.85)
                & df["dropoff_longitude"].between(-74.05, -73.70)
                & df["fare_amount"].between(0.50, 81.0)
                & df["trip_distance"].between(0.25, 24.43)
            )
            yield df.loc[valid, ["tpep_pickup_datetime", "pickup_latitude", "pickup_longitude"]]


if __name__ == "__main__":
    root_path = Path(__file__).resolve().parents[2]
    raw_folder = root_path / "data/nyc_yellow_taxi_2016_h1"
    lookup_path = root_path / "data/external/taxi_zone_region_lookup.csv"

    # Only use the centroids. Ignore the lookup's old region assignments.
    zone_lookup = pd.read_csv(lookup_path).set_index("LocationID")
    if not zone_lookup.index.is_unique:
        raise ValueError("The zone lookup must have one row per LocationID.")

    output_path = root_path / "data/interim/df_without_outliers.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(".csv.part")
    total_rows = 0

    # Write batches straight to disk, without loading three months into RAM.
    with temporary_path.open("w") as output_file:
        output_file.write("tpep_pickup_datetime,pickup_latitude,pickup_longitude\n")
        for month in [1, 2, 3]:
            data_path = raw_folder / f"yellow_tripdata_2016-{month:02d}.parquet"
            month_start = pd.Timestamp(year=2016, month=month, day=1)
            month_end = month_start + pd.DateOffset(months=1)
            monthly_rows = 0
            for cleaned in read_clean_batches(data_path, zone_lookup, month_start, month_end):
                cleaned.to_csv(output_file, index=False, header=False)
                monthly_rows += len(cleaned)
            total_rows += monthly_rows
            logger.info("%s: retained %s trips", data_path.name, monthly_rows)

    if total_rows == 0:
        raise ValueError("No trips remain after filtering. Check the inputs and zone lookup.")
    temporary_path.replace(output_path)
    logger.info("Saved %s trips using approximate zone-centroid locations", total_rows)
