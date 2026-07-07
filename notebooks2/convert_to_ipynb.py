"""Convert # %% delimited .py files to .ipynb notebooks."""
import re, json, os, sys

def py_to_nb(py_path):
    with open(py_path) as f:
        source = f.read()

    parts = re.split(r'\n# %%', source)
    cells = []
    for i, part in enumerate(parts):
        if i == 0:
            # first chunk before any # %%
            code = part
            if code.strip():
                cells.append({"cell_type": "code", "source": code.lstrip("\n"),
                              "metadata": {}, "outputs": [], "execution_count": None})
            continue
        m = re.match(r'\[markdown\]\s*\n(.*)', part.lstrip(), re.DOTALL)
        if m:
            md_src = m.group(1)
            cells.append({"cell_type": "markdown", "source": md_src, "metadata": {}})
        else:
            code = part.lstrip("\n")
            if code.strip():
                cells.append({"cell_type": "code", "source": code,
                              "metadata": {}, "outputs": [], "execution_count": None})

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.9.0"}
        },
        "cells": cells
    }
    out_path = py_path.replace(".py", ".ipynb")
    with open(out_path, "w") as f:
        json.dump(nb, f, indent=1)
    print(f"[converted] {os.path.basename(py_path)} -> {os.path.basename(out_path)}")

scripts = [
    "re_evaluation.py",
    "ner_evaluation.py",
    "ner_span_analysis.py",
]
for s in scripts:
    py_to_nb(os.path.join(os.path.dirname(os.path.abspath(__file__)), s))
