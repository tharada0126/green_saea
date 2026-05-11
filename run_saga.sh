#!/bin/sh
# マップ定義（ps→pretrain_100, rs→retrain_100など）
declare -A t_map
t_map[ps]="pretrain_100"
t_map[rs]="retrain_100"
t_map[pl]="pretrain_8192"
t_map[rl]="retrain_8192"
for i in $(seq 1 20)
do
    j=$((i-1))
    for instance in malaga paris stockholm
    do
        result_file="results_new_journal_${instance}/measure_result_ga_wo_surrogate_${j}.txt"
        if [ ! -f "${result_file}" ]; then
            echo "Running: SAGA.py ga_wo_surrogate.cfg ${instance} ${i} ${j}"
            ../SAEA_env2/bin/python SAGA.py ga_wo_surrogate.cfg ${instance} ${i} ${j}
        fi

        result_file="results_new_journal_${instance}/measure_result_pso_wo_surrogate_${j}.txt"
        if [ ! -f "${result_file}" ]; then
            echo "Running: SAPSO.py pso_wo_surrogate.cfg ${instance} ${i} ${j}"
            ../SAEA_env2/bin/python SAPSO.py pso_wo_surrogate.cfg ${instance} ${i} ${j}
        fi

        for t in ps rs pl rl
        do
            suffix=${t_map[$t]}
            result_file="results_new_journal_${instance}/measure_result_saga_${suffix}_${j}.txt"
            if [ ! -f "${result_file}" ]; then
                echo "Running: SAGA.py saga_${t}.cfg ${instance} ${i} ${j}"
                ../SAEA_env2/bin/python SAGA.py saga_${t}.cfg ${instance} ${i} ${j}
            fi

            result_file="results_new_journal_${instance}/measure_result_sapso_${suffix}_${j}.txt"
            if [ ! -f "${result_file}" ]; then
                echo "Running: SAPSO.py sapso_${t}.cfg ${instance} ${i} ${j}"
                ../SAEA_env2/bin/python SAPSO.py sapso_${t}.cfg ${instance} ${i} ${j}
            fi
        done
    done
done

