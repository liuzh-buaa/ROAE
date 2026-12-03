from pathlib import Path

import pandas as pd
from pylatex import Command, Document, MultiColumn, NoEscape, Table, Tabular
from pylatex.utils import NoEscape, bold


def second2time(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        if m > 0:
            return f'{h}h {m}m'
        else:
            return f'{h}h'
    elif m > 0:
        if s > 0:
            return f'{m}m {s}s'
        else:
            return f'{m}m'
    else:
        return f'{s}s'
    
# 定义一个 underline 函数
def underline(text):
    return Command('underline', text)


if __name__ == "__main__":
    # folder = "output/new_exp6"
    folder = "output/slow_exp"

    datasets = ["syn", "real"]
    robots_configs = [15, 20, 25]
    orders_configs = [200, 500, 1000]

    # 遍历 folder 下所有 csv 文件并获取文件名
    csv_files = [f.name for f in Path(folder).glob("*.csv")]
    results = dict()

    for file_name in csv_files:
        dataset, robots, orders = file_name.replace(".csv", "").split("_")[:3]
        robots = int(robots)
        orders = int(orders)
        df = pd.read_csv(Path(folder) / file_name)
        exp_name = f"{dataset}_{robots}_{orders}"
        results[exp_name] = dict()
        for index, row in df.iterrows():
            method = row['method']
            results[exp_name][method] = dict()
            for metric in ['distance', 'makespan', 'completed_time', 'reward', 'runtime']:
                results[exp_name][method][metric] = row[metric]

    robot_method_prefix = {
        'Nearest': 'nearest nearest nearest',
        'Earliest': 'earliest earliest nearest',
        'TSP': 'tsp tsp origin'
    }

    order_method_suffix = {
        'SQF': 'shortest_queue_first',
        'WLB': 'least_workload',
        'OR Tools': 'ortools'
    }

    for dataset in ['geekplus', 'syn']:
        for robot_method in ['Nearest', 'Earliest', 'TSP']:
            method_name = robot_method_prefix[robot_method] + ' ortools'
            str = 'OR Tools+' + robot_method
            for i in range(3):
                exp_name = f"{dataset}_{robots_configs[i]}_{orders_configs[i]}"
                str += f"&{results[exp_name][method_name]['makespan']:.2f}"
                str += f"&{results[exp_name][method_name]['completed_time']:.2f}"
                str += f"&{second2time(results[exp_name][method_name]['runtime'])}"
            print(str)
    exit(0)
    # 1. 创建文档对象
    doc = Document()

    # 3. 创建浮动表环境 (对应 \begin{table}[htbp])
    # position 参数控制 [htbp]
    with doc.create(Table(position='htbp')) as table:
        table.append(Command('centering'))
        table.append(Command('small'))
        table.add_caption('实验结果') # 对应 \caption{...}
        
        # 4. 创建实际的表格对齐环境 (对应 \begin{tabular}{|c|c|c|})
        # 这里定义了三列，都是居中(c)，且有竖线(|)
        with table.create(Tabular('l|ccc|ccc|ccc')) as tabular:
            for dataset in ['syn', 'real']:
                tabular.add_hline()
                dataset_name = 'Synth' if dataset == 'syn' else 'Real'
                layout = 'geekplus' if dataset == 'real' else 'syn'
                tabular.add_row((
                    bold('Dataset'), 
                    MultiColumn(3, align='|c', data=f'{dataset_name}-Small'), 
                    MultiColumn(3, align='|c', data=f'{dataset_name}-Medium'), 
                    MultiColumn(3, align='|c', data=f'{dataset_name}-Large')
                ))
                
                tabular.add_row((
                    bold('Metrics'),
                    MultiColumn(1, align='|c', data=NoEscape(r'Obj($\downarrow$)')),
                    NoEscape(r'CompT($\downarrow$)'),
                    MultiColumn(1, align='c|', data=NoEscape(r'Time($\downarrow$)')),
                    # 重复后面的部分...
                    NoEscape(r'Obj($\downarrow$)'),
                    NoEscape(r'CompT($\downarrow$)'),
                    MultiColumn(1, align='c|', data=NoEscape(r'Time($\downarrow$)')),
                    NoEscape(r'Obj($\downarrow$)'),
                    NoEscape(r'CompT($\downarrow$)'),
                    NoEscape(r'Time($\downarrow$)')
                ))
                tabular.add_hline()

                for order_method in ['SQF', 'WLB', 'OR Tools']:
                    for robot_method in ['Nearest', 'Earliest', 'TSP']:
                        method_name = robot_method_prefix[robot_method] + ' ' + order_method_suffix[order_method]
                        row_cell = [f'{order_method}+{robot_method}']
                        for i in range(3):
                            exp_name = f"{layout}_{robots_configs[i]}_{orders_configs[i]}"
                            row_cell.append(f"{results[exp_name][method_name]['makespan']:.2f}")
                            row_cell.append(f"{results[exp_name][method_name]['completed_time']:.2f}")
                            row_cell.append(f"{second2time(results[exp_name][method_name]['runtime'])}")
                        tabular.add_row(row_cell)
                tabular.add_hline() # 添加横线 \hline

                row_cell = ['JOTP']
                method_name = robot_method_prefix['Nearest'] + ' jotp'
                for i in range(3):
                    exp_name = f"{layout}_{robots_configs[i]}_{orders_configs[i]}"
                    row_cell.append(f"{results[exp_name][method_name]['makespan']:.2f}")
                    row_cell.append(f"{results[exp_name][method_name]['completed_time']:.2f}")
                    row_cell.append(f"{second2time(results[exp_name][method_name]['runtime'])}")
                tabular.add_row(row_cell)

                tabular.add_row(['JOTP-RL'] + [''] * 9)
                tabular.add_row(['PSMDRL'] + [''] * 9)
                tabular.add_hline() # 添加横线 \hline

                tabular.add_row(['Ours'] + [''] * 9)
            
            tabular.add_hline() # 添加横线 \hline

    print(table.dumps())
