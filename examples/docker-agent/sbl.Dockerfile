#FROM python:3.6
#FROM nvidia/cuda:9.0-cudnn7-runtime-ubuntu16.04
FROM nvidia/cuda:9.2-runtime-ubuntu18.04
ENV CUDNN_VERSION 7.2.1.38
LABEL com.nvidia.cudnn.version="${CUDNN_VERSION}"

RUN apt-get update && apt-get install -y --no-install-recommends \
            libcudnn7=$CUDNN_VERSION-1+cuda9.2 && \
    apt-mark hold libcudnn7 && \
    rm -rf /var/lib/apt/lists/*


#ADD ./examples/docker-agent /agent

# @TODO to be replaced with `pip install pommerman`

ADD ./examples/docker-agent /agent
ADD . /pommerman

RUN apt-get -y update && apt-get -y install git wget python-dev python3-dev libopenmpi-dev python-pip zlib1g-dev cmake libglib2.0-0 libsm6 libxext6 libfontconfig1 libxrender1
RUN apt-get install ssh
ENV VENV /root/venv
ENV CODE_DIR /root/code

RUN cd /pommerman &&\
    pip install virtualenv && \
    virtualenv $VENV --python=python3 && \
    . $VENV/bin/activate && \
    apt update && apt install -y libopenmpi-dev && pip install mpi4py \
 && pip install sklearn \
 && pip install dopaminekit dopamine \
 && pip install dopaminekit \
 && pip install dopamine \
 && pip install stable-baselines \
 && pip install . && \
    pip install --upgrade pip && \
    pip install pytest && \
    pip install pytest-cov && \
    pip install codacy-coverage && \
    pip install scipy && \
    pip install tqdm && \
    pip install joblib && \
    pip install zmq && \
    pip install dill && \
    pip install progressbar2 && \
    pip install mpi4py && \
    pip install cloudpickle && \
    pip install tensorflow-gpu==1.8.0 && \
    pip install click && \
    pip install opencv-python && \
    pip install numpy && \
    pip install pandas && \
    pip install pytest==3.5.1 && \
    pip install matplotlib && \
    pip install seaborn
#    pip install glob2 && \
#    pip install gym[atari,classic_control]==0.10.5
#    pip install gym[atari,classic_control]==0.10.5


# end @TODO

EXPOSE 10080

ENV NAME Agent

WORKDIR /agent

ENTRYPOINT service ssh restart && bash
#ENTRYPOINT ["top"] 
#"python"]
#CMD ["run_sbl.py"]
#CMD ["/bin/bash"]
