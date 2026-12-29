#!/bin/bash
set -eu

DOCKER_IMAGE=dannadori/voice-changer:20221028_220714
#DOCKER_IMAGE=voice-changer


MODE=$1
PARAMS=${@:2:($#-1)}

### DEFAULT VAR ###
DEFAULT_EX_PORT=18888
DEFAULT_USE_GPU=on # on|off
DEFAULT_VERBOSE=off # on|off

### ENV VAR ###
EX_PORT=${EX_PORT:-${DEFAULT_EX_PORT}}
USE_GPU=${USE_GPU:-${DEFAULT_USE_GPU}}
VERBOSE=${VERBOSE:-${DEFAULT_VERBOSE}}

#echo $EX_PORT $USE_GPU $VERBOSE

### INTERNAL SETTING ###
TENSORBOARD_PORT=6006
SIO_PORT=8080


### 
if [ "${MODE}" = "MMVC_TRAIN" ]; then
    echo "Starting training"

    docker run -it --gpus all --shm-size=128M \
        -v `pwd`/exp/${name}/dataset:/MMVC_Trainer/dataset \
        -v `pwd`/exp/${name}/logs:/MMVC_Trainer/logs \
        -v `pwd`/exp/${name}/filelists:/MMVC_Trainer/filelists \
        -v `pwd`/vc_resources:/resources \
        -e LOCAL_UID=$(id -u $USER) \
        -e LOCAL_GID=$(id -g $USER) \
        -e EX_IP="`hostname -I`" \
        -e EX_PORT=${EX_PORT} \
        -e VERBOSE=${VERBOSE} \        
        -p ${EX_PORT}:6006 $DOCKER_IMAGE "$@"

elif [ "${MODE}" = "MMVC" ]; then
    if [ "${USE_GPU}" = "on" ]; then
        echo "Starting MMVC (with gpu)"

        docker run -it --gpus all --shm-size=128M \
        -v `pwd`/vc_resources:/resources \
        -e LOCAL_UID=$(id -u $USER) \
        -e LOCAL_GID=$(id -g $USER) \
        -e EX_IP="`hostname -I`" \
        -e EX_PORT=${EX_PORT} \
        -e VERBOSE=${VERBOSE} \
        -p ${EX_PORT}:8080 $DOCKER_IMAGE "$@"
    else
        echo "Starting MMVC (only cpu)"
        docker run -it --shm-size=128M \
        -v `pwd`/vc_resources:/resources \
        -e LOCAL_UID=$(id -u $USER) \
        -e LOCAL_GID=$(id -g $USER) \
        -e EX_IP="`hostname -I`" \
        -e EX_PORT=${EX_PORT} \
        -e VERBOSE=${VERBOSE} \
        -p ${EX_PORT}:8080 $DOCKER_IMAGE "$@"

        # docker run -it --shm-size=128M \
        # -v `pwd`/vc_resources:/resources \
        # -e LOCAL_UID=$(id -u $USER) \
        # -e LOCAL_GID=$(id -g $USER) \
        # -e EX_IP="`hostname -I`" \
        # -e EX_PORT=${EX_PORT} \
        # -e VERBOSE=${VERBOSE} \
        # --entrypoint="" \
        # -p ${EX_PORT}:8080 $DOCKER_IMAGE /bin/bash

    fi

elif [ "${MODE}" = "SOFT_VC" ]; then
    if [ "${USE_GPU}" = "on" ]; then
        echo "Start Soft-vc"

        docker run -it --gpus all --shm-size=128M \
        -v `pwd`/vc_resources:/resources \
        -e LOCAL_UID=$(id -u $USER) \
        -e LOCAL_GID=$(id -g $USER) \
        -e EX_IP="`hostname -I`" \
        -e EX_PORT=${EX_PORT} \
        -e VERBOSE=${VERBOSE} \
        -p ${EX_PORT}:8080 $DOCKER_IMAGE "$@"
    else
        echo "Start Soft-vc withou GPU is not supported"
    fi

else
    echo "
usage: 
    $0 <MODE> <params...>
    MODE: select one of ['MMVC_TRAIN', 'MMVC', 'SOFT_VC']
" >&2
fi




# echo $EX_PORT


# echo "------"
# echo "$@"
# echo "------"

# # usage() {
# #     echo "
# # usage: 
# #     For training
# #         $0 [-t] -n <exp_name> [-b batch_size] [-r] 
# #             -t: Specify this to run in training mode. (train)
# #             -n: Name of the training run. (name)
# #             -b: Batch size. (batchsize)
# #             -r: Specify this when resuming training. (resume)
# #     For changing voice
# #         $0 [-v] [-c config] [-m model] [-g on/off]
# #             -v: Specify this to run in voice changer mode. (voice changer)
# #             -c: Config file name used for training. (config)
# #             -m: Name of the trained model file. (model)
# #             -g: GPU on/off. Default is on, so no need to specify it when using a GPU. (gpu)
# #             -p: port number
# #     For help
# #         $0 [-h]
# #             -h: show this help
# # " >&2
# # }
# # warn () {
# #     echo "! ! ! $1 ! ! !"
# #     exit 1
# # }


# # training_flag=false
# # name=999_exp
# # batch_size=10
# # resume_flag=false

# # voice_change_flag=false
# # config=
# # model=
# # gpu=on
# # port=8080
# # escape_flag=false

# # # Option parsing
# # while getopts tn:b:rvc:m:g:p:hx OPT; do
# #     case $OPT in
# #     t) 
# #         training_flag=true
# #         ;;
# #     n) 
# #         name="$OPTARG"
# #         ;;
# #     b) 
# #         batch_size="$OPTARG"
# #         ;;
# #     r) 
# #         resume_flag=true
# #         ;;
# #     v) 
# #         voice_change_flag=true
# #         ;;
# #     c) 
# #         config="$OPTARG"
# #         ;;
# #     m) 
# #         model="$OPTARG"
# #         ;;
# #     g) 
# #         gpu="$OPTARG"
# #         ;;
# #     p) 
# #         port="$OPTARG"
# #         ;;
# #     h | \?) 
# #         usage && exit 1
# #         ;;
# #     x)
# #         escape_flag=true
# #     esac
# # done


# # # Mode parsing
# # if $training_flag && $voice_change_flag; then
# #     warn "-t (training mode) and -v (voice changer mode) cannot be specified at the same time."
# # elif $training_flag; then
# #     echo "■■■  T R A I N I N G   M O D E   ■■■"
# # elif $voice_change_flag; then
# #     echo "■■■  V O I C E   C H A N G E R   M O D E  ■■■"
# # elif $escape_flag; then
# #     /bin/bash
# # else
# #     warn "Please specify either -t (training mode) or -v (voice changer mode)."
# # fi

# if [ "${MODE}" = "MMVC_TRAIN_INITIAL" ]; then
#     echo "Starting training"
# elif [ "${MODE}" = "MMVC" ]; then
#     echo "Starting MMVC"

#     docker run -it --gpus all --shm-size=128M \
#     -v `pwd`/vc_resources:/resources \
#     -e LOCAL_UID=$(id -u $USER) \
#     -e LOCAL_GID=$(id -g $USER) \
#     -e EX_IP="`hostname -I`" \
#     -e EX_PORT=${port} \
#     -p ${port}:8080 $DOCKER_IMAGE -v -c ${config} -m ${model}

# elif [ "${MODE}" = "MMVC_VERBOSE" ]; then
#     echo "Starting MMVC (verbose)"
# elif [ "${MODE}" = "MMVC_CPU" ]; then
#     echo "Starting MMVC (CPU)"
# elif [ "${MODE}" = "MMVC_CPU_VERBOSE" ]; then
#     echo "Starting MMVC (CPU)(verbose)"
# elif [ "${MODE}" = "SOFT_VC" ]; then
#     echo "Start Soft-vc"
# elif [ "${MODE}" = "SOFT_VC_VERBOSE" ]; then
#     echo "Start Soft-vc(verbose)"
# else
#     echo "
# usage: 
#     $0 <MODE> <params...>
#     EX_PORT: 
#     MODE: one of ['MMVC_TRAIN', 'MMVC', 'SOFT_VC']

#     For 'MMVC_TRAIN':
#         $0 MMVC_TRAIN_INITIAL -n <exp_name> [-b batch_size] [-r] 
#             -n: Name of the training run. (name)
#             -b: Batch size. (batchsize)
#             -r: Specify this when resuming training. (resume)
#     For 'MMVC'
#         $0 MMVC [-c config] [-m model] [-g on/off] [-p port] [-v]
#             -c: Config file name used for training. (config)
#             -m: Name of the trained model file. (model)
#             -g: GPU on/off. Default is on, so no need to specify it when using a GPU. (gpu)
#             -p: port number exposed from Docker
#             -v: verbose
#     For 'SOFT_VC'
#         $0 SOFT_VC [-c config] [-m model] [-g on/off]
#             -p: port exposed from docker container.
#             -v: verbose
# " >&2
# fi



# # if $training_flag; then
# #     if $resume_flag; then
# #         echo "Resuming training"
# #         docker run -it --gpus all --shm-size=128M \
# #             -v `pwd`/exp/${name}/dataset:/MMVC_Trainer/dataset \
# #             -v `pwd`/exp/${name}/logs:/MMVC_Trainer/logs \
# #             -v `pwd`/exp/${name}/filelists:/MMVC_Trainer/filelists \
# #             -v `pwd`/vc_resources:/resources \
# #             -e LOCAL_UID=$(id -u $USER) \
# #             -e LOCAL_GID=$(id -g $USER) \
# #             -p ${TENSORBOARD_PORT}:6006 $DOCKER_IMAGE -t -b ${batch_size} -r
# #     else
# #         echo "Starting training"
# #         docker run -it --gpus all --shm-size=128M \
# #             -v `pwd`/exp/${name}/dataset:/MMVC_Trainer/dataset \
# #             -v `pwd`/exp/${name}/logs:/MMVC_Trainer/logs \
# #             -v `pwd`/exp/${name}/filelists:/MMVC_Trainer/filelists \
# #             -v `pwd`/vc_resources:/resources \
# #             -e LOCAL_UID=$(id -u $USER) \
# #             -e LOCAL_GID=$(id -g $USER) \
# #             -p ${TENSORBOARD_PORT}:6006 $DOCKER_IMAGE -t -b ${batch_size}
# #     fi
# # fi

# # if $voice_change_flag; then
# #     if [[ -z "$config" ]]; then
# #         warn "Please specify the config file (-c)"
# #     fi
# #     if [[ -z "$model" ]]; then
# #         warn "Please specify the model file (-m)"
# #     fi
# #     if [ "${gpu}" = "on" ]; then
# #         echo "Mounting the GPU and starting."

# #         docker run -it --gpus all --shm-size=128M \
# #         -v `pwd`/vc_resources:/resources \
# #         -e LOCAL_UID=$(id -u $USER) \
# #         -e LOCAL_GID=$(id -g $USER) \
# #         -e EX_IP="`hostname -I`" \
# #         -e EX_PORT=${port} \
# #         -p ${port}:8080 $DOCKER_IMAGE -v -c ${config} -m ${model}
# #     elif [ "${gpu}" = "off" ]; then
# #         echo "Running on CPU only. The GPU cannot be used."
# #         docker run -it --shm-size=128M \
# #         -v `pwd`/vc_resources:/resources \
# #         -e LOCAL_UID=$(id -u $USER) \
# #         -e LOCAL_GID=$(id -g $USER) \
# #         -e EX_IP="`hostname -I`" \
# #         -e EX_PORT=${port} \
# #         -p ${port}:8080 $DOCKER_IMAGE -v -c ${config} -m ${model}
# #     else
# #         echo ${gpu}
# #         warn "Please specify -g as on or off."
        
# #     fi


# # fi


