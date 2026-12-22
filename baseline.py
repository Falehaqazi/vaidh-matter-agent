"""Benchmark adapter for the single-agent baseline: python baseline.py case.json"""
import sys
from vaidh.casefile import main

if __name__ == "__main__":
    main("baseline", sys.argv)
