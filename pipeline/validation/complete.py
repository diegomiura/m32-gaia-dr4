"""Complete the original three-field stellar and quasar neighborhoods."""
import os
from inputs import star_data

if __name__ == "__main__":
    os.environ["PILOT_ONLINE"] = "1"
    print(len(star_data()))
