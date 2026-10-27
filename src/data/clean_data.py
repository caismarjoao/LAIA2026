def filter_flights(data, config):
    filters = config.get("filters", {}).get("include", {})

    for column, accepted_values in filters.items():
        data = data[data[column].isin(accepted_values)]

    return data.drop(columns=["CANCELLED", "DIVERTED"], errors="ignore")

def handle_missing_values(data):
    return data.dropna()

def clean_data(data, config):
    data = filter_flights(data, config)
    data = handle_missing_values(data)
    return data