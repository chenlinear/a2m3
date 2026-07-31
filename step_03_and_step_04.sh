#!/bin/bash

# change <filter_strategy>, <NGC_1068_xray_flux_upper_limit_multiplier> and <remove_4FGL_DR2_leftmost_point>!

python step_03_process_observation_data.py "default" 1.0 False
python step_03_process_observation_data.py "schwarzschild_radius_0" 1.0 False

python step_03_process_observation_data.py "NGC_1068_xray_flux_upper_limit_multiplier_10" 10.0 False
python step_03_process_observation_data.py "NGC_1068_xray_flux_upper_limit_multiplier_100" 100.0 False

for (( name=0; name<16; name++ )); do
    # change <source_name>, <schwarzschild_radius> and <filter_strategy>!

    python step_04_filter_source.py "./runs/run_$name.json" "NGC_1068" 3.9e12 "default"
    python step_04_filter_source.py "./runs/run_$name.json" "TXS_0506p056" 9.3e12 "default"
    python step_04_filter_source.py "./runs/run_$name.json" "NGC_4151" 5.0e12 "default"
    python step_04_filter_source.py "./runs/run_$name.json" "CGCG_420m015" 5.9e13 "default"
    python step_04_filter_source.py "./runs/run_$name.json" "Circinus_Galaxy" 5.0e11 "default"
    python step_04_filter_source.py "./runs/run_$name.json" "NGC_7469" 2.66e12 "default"

    python step_04_filter_source.py "./runs/run_$name.json" "NGC_1068" 0.0 "schwarzschild_radius_0"
    python step_04_filter_source.py "./runs/run_$name.json" "TXS_0506p056" 0.0 "schwarzschild_radius_0"
    python step_04_filter_source.py "./runs/run_$name.json" "NGC_4151" 0.0 "schwarzschild_radius_0"
    python step_04_filter_source.py "./runs/run_$name.json" "CGCG_420m015" 0.0 "schwarzschild_radius_0"
    python step_04_filter_source.py "./runs/run_$name.json" "Circinus_Galaxy" 0.0 "schwarzschild_radius_0"
    python step_04_filter_source.py "./runs/run_$name.json" "NGC_7469" 0.0 "schwarzschild_radius_0"

    python step_04_filter_source.py "./runs/run_$name.json" "NGC_1068" 3.9e12 "NGC_1068_xray_flux_upper_limit_multiplier_10"
    python step_04_filter_source.py "./runs/run_$name.json" "NGC_1068" 3.9e12 "NGC_1068_xray_flux_upper_limit_multiplier_100"
done