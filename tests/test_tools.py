"""Each tool validates its arguments and is sandboxed."""

from __future__ import annotations

from pathlib import Path

from src.tools.calculator import Calculator
from src.tools.corpus_search import CorpusSearch
from src.tools.kvstore import KVStore
from src.tools.units import Units


def test_calculator_evaluates_and_rejects_non_arithmetic():
    calc = Calculator()
    assert calc.call({"expression": "3 * 14 + 2"}).value == "44"
    assert not calc.call({"expression": "__import__('os').system('echo hi')"}).ok
    assert not calc.call({"expression": "1 / 0"}).ok
    assert not calc.call({}).ok


def test_units_converts_and_validates():
    units = Units()
    assert units.call({"op": "c_to_f", "value": 100}).value == "212"
    assert (
        units.call({"op": "days_between", "date_a": "2024-01-01", "date_b": "2024-03-01"}).value
        == "60"
    )
    assert not units.call({"op": "c_to_f"}).ok  # missing value
    assert not units.call({"op": "nonsense", "value": 1}).ok


def test_kvstore_roundtrips_and_is_sandboxed(tmp_path: Path):
    store = KVStore(root=tmp_path, initial={"alpha": 5})
    assert store.call({"op": "get", "key": "alpha"}).value == "5"
    assert store.call({"op": "set", "key": "beta", "value": "9"}).ok
    assert store.call({"op": "get", "key": "beta"}).value == "9"
    # Sandbox: keys that try to escape the store are rejected, not followed.
    assert not store.call({"op": "get", "key": "../../etc/passwd"}).ok
    assert not store.call({"op": "get", "key": "nested/evil"}).ok
    assert not store.call({"op": "get", "key": "missing"}).ok


def test_corpus_search_retrieves_the_relevant_document():
    search = CorpusSearch()
    hit = search.call({"query": "Zubrowka chartered free city year"})
    assert hit.ok and "Zubrowka" in hit.value
