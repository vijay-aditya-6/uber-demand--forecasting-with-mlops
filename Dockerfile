# set up the base image
FROM python:3.12.7

# set the working directory
WORKDIR /app/

# copy the requirements file to workdir
COPY requirements-docker.txt .

# install the requirements
RUN pip install -r requirements-docker.txt

# copy the data files
COPY ./data/external/taxi_zone_region_lookup.csv ./data/external/taxi_zone_region_lookup.csv
COPY ./data/processed/test.csv ./data/processed/test.csv

# copy the models
COPY ./models/ ./models/

# copy the code files
COPY ./app.py ./app.py
COPY ./params.yaml ./params.yaml

# expose the port on the container
EXPOSE 8000

# run the streamlit app
CMD [ "streamlit", "run", "app.py", "--server.port", "8000", "--server.address", "0.0.0.0"]
