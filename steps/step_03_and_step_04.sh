#!/bin/bash

# Usage: bash ~/a2m3/steps/step_03_and_step_04.sh

# change <filter_strategy>!

python ~/a2m3/steps/step_03_process_observation_data.py "default"

for (( name=12; name<16; name++ )); do
    # change <source_name> and <filter_strategy>!

    python ~/a2m3/steps/step_04_filter_source.py "~/a2m3/runs/run_$name.json" "NGC_1068" "default"
    python ~/a2m3/steps/step_04_filter_source.py "~/a2m3/runs/run_$name.json" "TXS_0506p056" "default"
    python ~/a2m3/steps/step_04_filter_source.py "~/a2m3/runs/run_$name.json" "NGC_4151" "default"
    python ~/a2m3/steps/step_04_filter_source.py "~/a2m3/runs/run_$name.json" "CGCG_420m015" "default"
    python ~/a2m3/steps/step_04_filter_source.py "~/a2m3/runs/run_$name.json" "Circinus_Galaxy" "default"
    python ~/a2m3/steps/step_04_filter_source.py "~/a2m3/runs/run_$name.json" "NGC_7469" "default"
done
