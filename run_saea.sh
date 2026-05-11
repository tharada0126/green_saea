#!/bin/sh

for i in $(seq 1 20)
do
    j=$((i-1))
    for instance in malaga paris stockholm
    do
	    for t in ps rs pl rl
	    do
		../SAEA_env2/bin/python SAPSO.py sapso_${t}.cfg ${instance} ${i} ${j} 
	done
    done
done
