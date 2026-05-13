import json
import csv
import os

class BenchmarkStore:
    def __init__(self, storage_dir="results"):
        self.storage_dir = storage_dir
        os.makedirs(storage_dir, exist_ok=True)

    def save_results(self, results, filename_prefix="benchmark"):
        timestamp = results[0]['timestamp'].replace(" ", "_").replace(":", "-") if results else "empty"
        json_path = os.path.join(self.storage_dir, f"{filename_prefix}_{timestamp}.json")
        csv_path = os.path.join(self.storage_dir, f"{filename_prefix}_{timestamp}.csv")

        # Save JSON
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=4, default=str)

        # Save CSV
        if results:
            keys = results[0].keys()
            with open(csv_path, 'w', newline='') as f:
                dict_writer = csv.DictWriter(f, fieldnames=keys)
                dict_writer.writeheader()
                dict_writer.writerows(results)

        return json_path, csv_path

    def load_all_results(self):
        all_results = []
        for file in os.listdir(self.storage_dir):
            if file.endswith(".json"):
                with open(os.path.join(self.storage_dir, file), 'r') as f:
                    all_results.append(json.load(f))
        return all_results
