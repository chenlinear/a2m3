#!/bin/bash

CONFIG_PATH="${1:?Error: Please provide a config path. Usage: bash ~/a2m3/steps/step_02_generate_dataset_density.sh '~/a2m3/runs/run_name.json'}"

NUMBER_OF_INSTANCES=4

START_TIME=$SECONDS

RUN_NAME=$(basename "$CONFIG_PATH" .json)
BASE_PATH=$(python -c "import json, os; print(json.load(open(os.path.abspath(os.path.expanduser('$CONFIG_PATH'))))['path'])")
NUMBER_OF_SIMULATIONS_PER_CHUNK=$(python -c "import json, os; print(json.load(open(os.path.abspath(os.path.expanduser('$CONFIG_PATH'))))['number_of_simulations_per_chunk'])")
NUMBER_OF_CHUNKS=$(python -c "import json, os; print(json.load(open(os.path.abspath(os.path.expanduser('$CONFIG_PATH'))))['number_of_chunks'])")
PROTON_CUTOFF=$(python -c "import json, os; print(json.load(open(os.path.abspath(os.path.expanduser('$CONFIG_PATH'))))['proton_cutoff'])")

DATASET_LABEL_DIR="$BASE_PATH/runs/$RUN_NAME/dataset_label"
DATASET_DENSITY_DIR="$BASE_PATH/runs/$RUN_NAME/dataset_density"
mkdir -p "$DATASET_DENSITY_DIR"

LOG_FILE="$BASE_PATH/runs/$RUN_NAME/step_02_generate_dataset_density.log"
# clear the log file
: > "$LOG_FILE"
# define a log function
log() {
    echo "$1" >> "$LOG_FILE"
}

STEP=$(( (NUMBER_OF_CHUNKS + NUMBER_OF_INSTANCES - 1) / NUMBER_OF_INSTANCES ))
TOTAL_CORES=$(nproc)
CORES_PER_INSTANCE=$(( TOTAL_CORES / NUMBER_OF_INSTANCES ))

log "Total number of CPU cores: $TOTAL_CORES"

run_worker() {
    local start_chunk_id=$1
    local end_chunk_id=$2
    local start_core=$3
    local end_core=$4

    log "Worker started for chunk range [$start_chunk_id, $end_chunk_id] on cores [$start_core-$end_core]."

    while true; do
        # taskset limits the CPU cores this instance can use
        taskset -c "$start_core-$end_core" \
        python ~/a2m3/steps/step_02_generate_dataset_density.py "$DATASET_LABEL_DIR" "$DATASET_DENSITY_DIR" "$NUMBER_OF_SIMULATIONS_PER_CHUNK" "$PROTON_CUTOFF" "$start_chunk_id" "$end_chunk_id"

        if [ $? -eq 0 ]; then
            log "Worker finished successfully for chunk range [$start_chunk_id, $end_chunk_id]."
            break
        else
            log "Worker crashed for chunk range [$start_chunk_id, $end_chunk_id]. Restarting..."
            # Prevent aggressive looping if there's a systemic error
            sleep 2
        fi
    done
}

for (( i=0; i<$NUMBER_OF_INSTANCES; i++ )); do
    START_CHUNK_ID=$(( i * STEP ))
    END_CHUNK_ID=$(( (i + 1) * STEP - 1 ))

    # Ensure we don't exceed the total number of simulations
    if [ "$END_CHUNK_ID" -ge "$NUMBER_OF_CHUNKS" ]; then
        END_CHUNK_ID=$(( NUMBER_OF_CHUNKS - 1 ))
    fi

    START_CORE=$(( i * CORES_PER_INSTANCE ))
    END_CORE=$(( (i + 1) * CORES_PER_INSTANCE - 1 ))

    if [ "$START_CHUNK_ID" -lt "$NUMBER_OF_CHUNKS" ]; then
        run_worker "$START_CHUNK_ID" "$END_CHUNK_ID" "$START_CORE" "$END_CORE" &
    fi
done

wait

END_TIME=$SECONDS
DURATION=$(( END_TIME - START_TIME ))
FORMATTED_TIME=$(printf '%02dh:%02dm:%02ds\n' $((DURATION/3600)) $((DURATION%3600/60)) $((DURATION%60)))
log "All simulation instances have completed. Total runtime: $FORMATTED_TIME."