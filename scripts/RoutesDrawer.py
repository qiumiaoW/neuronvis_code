import csv
import os

import pandas as pd
import plotly.express as px
from plotly.subplots import make_subplots
import tkinter as tk
from tkinter import filedialog
from visualization import *

def read_csv(file):
    data=pd.read_csv(file,index_col=0)
    return data

def plot_data(data, name, lines):
    fig = make_subplots(rows=1, cols=1, specs=[[{'type': 'scatter'}]])
    fig.add_trace(px.line_3d(data, x="x", y="y", z="z"))
    fig.update_layout(scene=dict(aspectmode='data'))
    fig.show()
    lines[name] = len(lines) + 1

def on_click(event, lines):
    if event.point_id:
        id = lines[event.trace_name]
        num = int(input(f'Enter number for line {id}: '))
        lines[event.trace_name] = num

def main():
    root = tk.Tk()
    root.withdraw()
    folder = filedialog.askdirectory()
    lines = {}
    for filename in os.listdir(folder):
        if filename.endswith('.csv'):
            path = os.path.join(folder, filename)
            data = read_csv(path)
            plot_data(data, filename, lines)
    with open('lines.txt', 'w') as f:
        for key, value in lines.items():
            f.write(f'{key}, {value}\n')

if __name__ == '__main__':
    main()