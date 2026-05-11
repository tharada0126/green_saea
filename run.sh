#!/bin/sh

for i in $(seq 5 20)
do
    j=$((i-1))
    for instance in malaga paris stockholm
    do
        ../SAEA_env2/bin/python SAGA.py ga_wo_surrogate.cfg ${instance} ${i} ${j} 
        ../SAEA_env2/bin/python SAPSO.py pso_wo_surrogate.cfg ${instance} ${i} ${j} 
    done
done
