"""Tamashii Diner: a 3D restaurant for spirits.

    python main.py
    python main.py --skip-title
    python main.py --shop full
    python main.py --shot room.png --view Kitchen --size 1920x1080
"""

import argparse

from panda3d.core import load_prc_file_data


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", default="1600x900", help="window size, WIDTHxHEIGHT")
    parser.add_argument("--view", default="Overview", help="starting view")
    parser.add_argument("--shot", metavar="FILE", help="save one picture and quit, without opening a window")
    parser.add_argument("--skip-title", action="store_true", help="go straight into the game")
    parser.add_argument("--shop", choices=("small", "full"), default="small",
                        help="the three-table starter shop, or the full restaurant")
    options = parser.parse_args()
    width, height = (int(n) for n in options.size.lower().split("x"))

    load_prc_file_data("", f"""
        window-title Tamashii Diner
        win-size {width} {height}
        textures-power-2 none
        audio-library-name null
        sync-video true
        {"window-type offscreen" if options.shot else ""}
    """)

    from lantern_house.app import LanternHouse
    LanternHouse(options).run()


if __name__ == "__main__":
    main()
