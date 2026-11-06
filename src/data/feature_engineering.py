def create_delay_class(data, config):
    target_config = config["target"]
    input_column = target_config["input_column"]
    output_column = target_config["output_column"]
    classes = target_config["classes"]

    def classify_delay(delay):
        for class_value, limits in classes.items():
            minimum = limits["min"]
            maximum = limits["max"]

            above_minimum = minimum is None or delay >= minimum
            below_maximum = maximum is None or delay <= maximum

            if above_minimum and below_maximum:
                return int(class_value)

        raise ValueError(f"Delay value has no matching class: {delay}")

    data[output_column] = data[input_column].apply(classify_delay)
    return data.drop(columns=[input_column])


def feature_engineering(data, config):
    data = create_delay_class(data, config)
    return data
