#!/bin/bash

set -eu

MODE=$1
PARAMS=${@:2:($#-1)}


echo "------"
echo "$@"
echo "TYPE: $MODE"
echo "PARAMS: $PARAMS"
# echo "VERBOSE: $VERBOSE"
echo "------"

#cd /voice-changer-internal/voice-change-service
# Start
if  [ "${MODE}" = "MMVC" ] ; then
    # if [[ -e /resources/setting.json ]]; then
    #     echo "Using the specified settings (setting.json)."
    #     cp /resources/setting.json ../frontend/dist/assets/setting.json
    # fi

    # find /resources/ -type f -name "config.json" | xargs -I{} sh -c 'echo "Copying config.json." && cp {} ./'
    find /resources/ -type f -name "*.pth"       | xargs -I{} sh -c 'echo "Copying `basename {}`." && cp {} ./'
    find /resources/ -type f -name "*.onnx"       | xargs -I{} sh -c 'echo "Copying `basename {}`." && cp {} ./'

    echo "Starting MMVC"
    python3 MMVCServerSIO.py -t MMVC $PARAMS #2>stderr.txt

elif [ "${MODE}" = "TRAIN" ] ; then
    python3 -m tensorboard.main --logdir MMVC_Trainer/logs --port 6006 --host 0.0.0.0 &
    python3 MMVCServerSIO.py -t TRAIN $PARAMS
fi


