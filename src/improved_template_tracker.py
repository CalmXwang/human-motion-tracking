"""Run this file to watch original template matching versus the V2 tracker."""
from improved_mean_shift_tracker import main


if __name__ == "__main__":
    main(default_algorithm="template")
