from helix_ultimate.benchmark.benchmark_store import BenchmarkStore
import os

def test_store():
    store = BenchmarkStore("test_results")
    data = [{'model': 'Test', 'timestamp': '2023-01-01 12:00:00'}]
    json_p, csv_p = store.save_results(data)

    assert os.path.exists(json_p)
    assert os.path.exists(csv_p)

    loaded = store.load_all_results()
    assert len(loaded) >= 1
    print("BenchmarkStore test successful.")

    # Cleanup
    os.remove(json_p)
    os.remove(csv_p)
    os.rmdir("test_results")

if __name__ == "__main__":
    test_store()
