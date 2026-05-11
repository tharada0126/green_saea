import numpy as np
import pandas as pd

def read_measurement_data_from_file(file_name):
    data = {}
    with open(file_name, 'r') as file:
        for line in file:
            parts = line.strip().split(':')
            key = parts[0].strip()
            value = ':'.join(parts[1:]).strip()
            data[key] = eval(value)
    return data

def summarize_measurement(root_dir):
    # file names are measure_result_{algoname}_{seed}.txt
    algo_names = ["pso_wo_surrogate", "sapso_pretrain_8192", "sapso_retrain_100"]
    # calculate mean and std of each algorithm
    # metrics are pkg, dram, and duration
    metrics = ["pkg", "dram", "duration"]
    seeds = {
        "pso_wo_surrogate": [0],
        "sapso_pretrain_8192": [0, 1, 2, 3, 4],
        "sapso_retrain_100": [0]
    }
    # algorithmic part is evaluations, training, prediction, initialization, and update
    parts = ["evaluations", "training", "prediction", "initialization", "update"]
    # dataframe format is
    # index1: algo_name
    # index2: metric
    # columns: mean and std for each algorithmic part
    # the last column: total of columns
    arrays = [algo_names, metrics]
    multiindex = pd.MultiIndex.from_product(arrays, names=["algo_name", "metric"])
    df = pd.DataFrame(index=multiindex, columns=parts)
    # calculate for each algorithm
    for algo in algo_names:
        # read data for each seed
        data = []
        for seed in seeds[algo]:
            file_name = f"{root_dir}/measure_result_{algo}_{seed}.txt"
            data.append(read_measurement_data_from_file(file_name))
        # calculate mean and std for each metric
        for metric in metrics:
            # calculate mean and std for each algorithmic part
            for part in parts:
                values = []
                for i in range(len(data)):
                    values.append(data[i][metric][part])
                df.loc[(algo, metric), part] = np.mean(values)
                df.loc[(algo, metric), f"{part}_std"] = np.std(values)
            # calculate total
            df.loc[(algo, metric), "total"] = np.sum(df.loc[(algo, metric), parts])
    # save to csv
    df.to_csv(f"{root_dir}/measurement_summary.csv")

if __name__ == "__main__":
    root_dir = "results"
    summarize_measurement(root_dir)
            