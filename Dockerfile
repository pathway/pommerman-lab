FROM python:3.6

RUN apt-get -y update && apt-get -y install git \
  wget \
  python-dev \
  python3-dev \
  libopenmpi-dev \
  python-pip \
  zlib1g-dev \
  cmake \
  python-opencv \
  libgl1-mesa-dev \
  libglu1-mesa-dev \
  freeglut3-dev

ADD examples/docker-agent /agent

ADD . /pommerman
RUN cd /pommerman && pip install .

EXPOSE 10080

ENV NAME Agent

# Run app.py when the container launches
WORKDIR /agent
ENTRYPOINT ["python"]
CMD ["run.py"]
