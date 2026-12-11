import numpy as np


def create_delay_class(data, config):
    target_config = config["target"]
    input_column = target_config["input_column"]
    output_column = target_config["output_column"]
    classes = target_config["classes"]

    # Vectorised (a row-by-row apply builds millions of Python objects): the
    # first class whose [min, max] contains the delay wins; None = unbounded.
    delays = data[input_column].to_numpy()
    result = np.zeros(len(delays), dtype=np.int64)
    assigned = np.zeros(len(delays), dtype=bool)
    for class_value, limits in classes.items():
        match = ~assigned
        if limits["min"] is not None:
            match &= delays >= limits["min"]
        if limits["max"] is not None:
            match &= delays <= limits["max"]
        result[match] = int(class_value)
        assigned |= match
    if not assigned.all():
        raise ValueError(f"Delay value has no matching class: {delays[~assigned][0]}")

    data[output_column] = result
    # In place, like the new column above: drop() would copy the whole table.
    del data[input_column]
    return data


def feature_engineering(data, config):
    data = create_delay_class(data, config)
    return data
